"""Probe pose outliers against one frozen field and fixed neighboring cameras.

Run in the saved native GeoSVR environment. This is a diagnostic: no map update,
no replacement of official poses, and no claim of absolute pose accuracy.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from src.config import cfg
from src.dataloader.data_pack import DataPack
from src.dataloader.pose_inputs import camera_table, interpolate_heldout_poses, write_camera_table
from src.geosvr_ba import depth_and_background, set_camera_pose
from src.geosvr_camera import configure_geometry_camera, pose_intrinsics
from src.corner_ray_pose import SH0RayField
from src.shared_svraster_ba import grayscale_images, RenderedSurface
from src.surface_patch_pose import SurfacePatchPhoto
from src.sh_pose_photo import SHPosePhoto
from src.pose_solver import solve_pose_system
from src.sparse_voxel_model import SparseVoxelModel
from src.shared_svraster_eval import render_scores


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--frames',type=int,nargs='+',default=[94,180,288,301,385,93,179,287])
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--steps',type=int,default=8)
    args=parser.parse_args()
    root=args.run.resolve();out=args.output_dir.resolve();out.mkdir(parents=True,exist_ok=False)
    started=perf_counter()
    record=json.loads((root/'run.json').read_text());meta=json.loads((root/'input_manifest.json').read_text())
    if record['status']!='complete' or record['color_layout']!='voxel':
        parser.error('Requires a completed native voxel-SH run')
    initial=camera_table(root/'pose_init.txt',meta['frames']);saved=camera_table(root/'pose_final.txt',meta['frames'])
    targets=np.asarray(sorted(set(args.frames)));train=np.asarray(record['train_frames'])
    anchors=np.setdiff1d(train,targets)
    times=np.asarray([f['timestamp'] for f in meta['frames']])
    reference=saved.copy();reference[targets]=interpolate_heldout_poses(initial,saved,times,anchors,targets)
    variants={'initial':saved.copy(),'optimized':saved.copy(),'neighbor_reference':reference.copy()}
    variants['initial'][targets]=initial[targets]
    cfg.merge_from_file(str(root/'geosvr/config.yaml'))
    pack=DataPack(cfg.data,cfg.model.white_background)
    ids={Path(f['image']).stem:i for i,f in enumerate(meta['frames'])};cameras=[None]*len(ids)
    for camera in list(pack.get_train_cameras())+list(pack.get_test_cameras()):
        i=ids[camera.image_name];cameras[i]=camera;configure_geometry_camera(camera,meta);set_camera_pose(camera,reference[i])
    model=SparseVoxelModel(cfg.model);model.load_iteration(record['final_iteration']);model.n_samp_per_vox=1
    versions={name:getattr(model,name)._version for name in ('_geo_grid_pts','_sh0','_shs')}
    model.freeze_vox_geo()
    gray=grayscale_images(cameras);depths=torch.zeros_like(gray);background=gray.new_zeros((len(cameras),3))
    pairs=[]
    for target in targets:
        neighbors=anchors[np.argsort(np.abs(times[anchors]-times[target]))[:10]]
        pairs.extend((int(anchor),int(target)) for anchor in sorted(neighbors))
    needed=sorted(set([*targets,*[a for a,b in pairs]]))
    with torch.no_grad():
        for i in needed:
            depths[i],background[i]=depth_and_background(model,cameras[i])
    k=pose_intrinsics(meta)
    patch=SurfacePatchPhoto(None,gray,reference,k,np.random.default_rng(3721),centers=256,per_pair=48,
                            surface_query=RenderedSurface(depths),pairs=pairs)
    photo_depths=torch.zeros_like(depths);photo_depths[targets]=depths[targets]
    field=SH0RayField(model,near=.02,far=40.)
    try:
        photo=SHPosePhoto(field,cameras,reference,photo_depths,gray,k,np.random.default_rng(3722),.25,background=background)
    except ValueError as error:
        if str(error)!='No opaque textured rays for the SH camera factor':raise
        photo=None
    print('Probe targets',targets.tolist(),'patches',patch.patch_count,'SH rays',len(photo.ids) if photo else 0,flush=True)
    histories={}
    for name,rendered in [('neighbor_patch_only',None),('neighbor_patch_and_sh',photo)]:
        poses,history=solve_pose_system(reference.copy(),initial,patch,rendered,args.steps,
            pose_rotation_sigma=.06,pose_position_sigma=.20,movable_cameras=targets)
        np.testing.assert_array_equal(poses[np.setdiff1d(np.arange(len(saved)),targets)],saved[np.setdiff1d(np.arange(len(saved)),targets)])
        variants[name]=poses;histories[name]=history
        print(name,'accepted',sum(h['accepted'] for h in history),flush=True)
    errors={name:patch.evaluate(poses,jacobian=False)[0] for name,poses in variants.items()}
    common=np.logical_and.reduce([np.isfinite(error) for error in errors.values()])
    target_ids=patch.b.cpu().numpy()
    photo_errors={name:photo.evaluate(poses,jacobian=False)[0] for name,poses in variants.items()} if photo else {}
    report=dict(source_run=str(root),diagnostic_only=True,field_updates=0,frames=targets.tolist(),
        anchors='Fixed training cameras excluding every probed frame; nearest10 by time',
        reference='Interpolate neighboring camera corrections; retain original camera relative motion',
        patch_selection='One common patch set at neighbor reference; fixed across candidate poses',
        scoring_scope='Frozen-field and cross-image consistency, not independent pose ground truth',
        patch_counts={str(i):int(patch.target_patch_counts[i]) for i in targets},results={},histories=histories)
    initial_centers=np.linalg.inv(initial)[:,:3,3]
    for name,poses in variants.items():
        centers=np.linalg.inv(poses)[:,:3,3]
        angles=np.rad2deg(Rotation.from_matrix(poses[:,:3,:3]@initial[:,:3,:3].transpose(0,2,1)).magnitude())
        rows=[]
        for i in targets:
            selected=(target_ids==i)&common
            e=errors[name][selected]
            with torch.no_grad():
                set_camera_pose(cameras[i],poses[i]);rgb=model.render(cameras[i],ss=1.)['color']
                psnr,ssim=render_scores(rgb,cameras[i].image.cuda())
            row=dict(frame=int(i),split='train' if i in train else 'heldout',
                displacement_from_initial_m=float(np.linalg.norm(centers[i]-initial_centers[i])),
                rotation_from_initial_deg=float(angles[i]),common_patch_pixels=int(selected.sum()),
                mean_robust_patch_loss=float(np.mean(8*(np.sqrt(1+(e/2)**2)-1))) if len(e) else None,
                median_gray_residual=float(np.median(np.abs(e))*.06) if len(e) else None,
                frozen_map_render_psnr=psnr,frozen_map_render_ssim=ssim)
            if photo:
                photometric=photo_errors[name][np.repeat(photo.ids,3)==i]
                row['mean_robust_sh_loss']=float(np.mean(8*(np.sqrt(1+(photometric/2)**2)-1))) if len(photometric) else None
            rows.append(row)
        report['results'][name]=rows
        write_camera_table(out/f'pose_{name}.txt',[dict(f,w2c=p) for f,p in zip(meta['frames'],poses)])
    report['field_versions_unchanged']=all(getattr(model,name)._version==version for name,version in versions.items())
    if not report['field_versions_unchanged']:raise RuntimeError('Diagnostic changed the field')
    report['seconds']=perf_counter()-started
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
