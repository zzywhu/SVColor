"""Audit localization budgets on one frozen field; preserve the original results.

Run with the native GeoSVR CUDA/src paths ahead of the repository on PYTHONPATH.
No scene parameters or training-camera poses are optimized in this diagnostic.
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
from src.dataloader.pose_inputs import camera_table, write_camera_table
from src.geosvr_ba import set_camera_pose
from src.geosvr_camera import configure_geometry_camera, pose_intrinsics
from src.shared_svraster_ba import grayscale_images, localize_heldout_cameras, camera_with_pose
from src.shared_svraster_eval import bgr8, render_scores, panel, write_image, write_rows, evaluate_lidar_reprojections
from src.sparse_voxel_model import SparseVoxelModel


@torch.no_grad()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--budgets',type=int,nargs='+',default=[4,8,12])
    parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--render-existing',action='store_true',help='Export full PNGs from already saved pose snapshots without solving again')
    parser.add_argument('--sampling',choices=('resample','fixed'),default='resample')
    args=parser.parse_args()
    budgets=sorted(set(args.budgets))
    if not budgets or budgets[0]<4:parser.error('Include the unchanged four-round baseline or larger budgets')
    root=args.run.resolve();record=json.loads((root/'run.json').read_text())
    if record['status']!='complete' or record['color_layout'] not in ('voxel','corner','corner_sh0'):
        parser.error('This diagnostic requires a completed GeoSVR field and its matching CUDA extension')
    folder='heldout_convergence' if args.sampling=='resample' else 'heldout_fixed_samples'
    out=(args.output_dir or root/folder).resolve()
    if args.render_existing:
        existing=json.loads((out/'summary.json').read_text())
        if Path(existing['source_run']).resolve()!=root:raise ValueError('Localization snapshots belong to another run')
        budgets=existing['budgets']
    else:out.mkdir(parents=True,exist_ok=False)
    started=perf_counter()
    meta=json.loads((root/'input_manifest.json').read_text())
    cfg.merge_from_file(str(root/'geosvr/config.yaml'))
    pack=DataPack(cfg.data,cfg.model.white_background)
    saved=camera_table(root/'pose_final.txt',meta['frames'])
    initial=camera_table(root/'pose_init.txt',meta['frames'])
    train,test=np.asarray(record['train_frames']),np.asarray(record['heldout_frames'])
    ids={Path(frame['image']).stem:i for i,frame in enumerate(meta['frames'])}
    cameras=[None]*len(ids)
    for camera in list(pack.get_train_cameras())+list(pack.get_test_cameras()):
        index=ids[camera.image_name];cameras[index]=camera
        configure_geometry_camera(camera,meta);set_camera_pose(camera,saved[index])
    if any(camera is None for camera in cameras):raise ValueError('Missing native camera')
    model_type=SparseVoxelModel
    if record['color_layout']=='corner':
        from src.geosvr_corner import CornerSparseVoxelModel
        model_type=CornerSparseVoxelModel
    elif record['color_layout']=='corner_sh0':
        from src.geosvr_mixed import MixedSparseVoxelModel
        model_type=MixedSparseVoxelModel
    model=model_type(cfg.model);model.load_iteration(record['final_iteration'])
    for name in ('_geo_grid_pts','_sh0','_shs'):
        if not torch.isfinite(getattr(model,name)).all():raise FloatingPointError(name)
    # Tensor version counters detect accidental in-place scene updates below.
    versions={name:getattr(model,name)._version for name in ('_geo_grid_pts','_sh0','_shs')}
    tables,metrics,images={},{},{}
    selected=set(np.linspace(0,len(test)-1,4,dtype=int))
    previous=None

    def render_budget(round_index,poses):
        # Serialized quaternion tables can incur sub-nanometre rounding. The
        # live solver is checked bit-exactly in observe(), before serialization.
        np.testing.assert_allclose(poses[train],saved[train],atol=1e-9,rtol=0)
        name=f'round_{round_index:02d}';tables[name]=poses.copy()
        rows=[];images[name]={}
        render_dir=out/name/'heldout';render_dir.mkdir(parents=True,exist_ok=True)
        for i,frame in enumerate(test):
            camera=camera_with_pose(cameras[frame],poses[frame])
            rgb=model.render(camera,ss=1.)['color']
            psnr,ssim=render_scores(rgb,camera.image.cuda())
            rows.append(dict(frame=int(frame),psnr_db=psnr,ssim=ssim))
            image=bgr8(rgb);write_image(render_dir/f'{frame:06d}.png',image)
            if i in selected:images[name][int(frame)]=image
        write_rows(out/f'{name}_render_per_frame.csv',rows)
        metrics[name]={key:float(np.mean([row[key] for row in rows])) for key in ('psnr_db','ssim')}

    if args.render_existing:
        for budget in budgets:
            name=f'round_{budget:02d}'
            poses=camera_table(out/f'pose_{name}.txt',meta['frames'])
            render_budget(budget,poses)
            for key in ('psnr_db','ssim'):
                np.testing.assert_allclose(metrics[name][key],existing['rendering'][name][key],atol=1e-5,rtol=0)
        existing['full_native_pngs']=True
        existing['image_export_seconds']=perf_counter()-started
        (out/'summary.json').write_text(json.dumps(existing,indent=2)+'\n')
        print('Exported all heldout PNGs at saved localization budgets; metrics reproduced.',flush=True)
        return

    gray=grayscale_images(cameras)

    def observe(round_index,poses,information):
        nonlocal previous
        np.testing.assert_array_equal(poses[train],saved[train])
        centres=np.linalg.inv(poses[test])[:,:3,3]
        if previous is not None:
            delta=np.linalg.norm(centres-np.linalg.inv(previous[test])[:,:3,3],axis=1)
            angles=np.rad2deg(np.linalg.norm(Rotation.from_matrix(
                poses[test,:3,:3]@previous[test,:3,:3].transpose(0,2,1)).as_rotvec(),axis=1))
            information.update(median_round_translation_m=float(np.median(delta)),
                p90_round_translation_m=float(np.quantile(delta,.9)),median_round_rotation_deg=float(np.median(angles)))
        previous=poses.copy()
        if round_index not in budgets:return
        name=f'round_{round_index:02d}'
        write_camera_table(out/f'pose_{name}.txt',[dict(frame,w2c=pose) for frame,pose in zip(meta['frames'],poses)])
        render_budget(round_index,poses)
        if round_index==4:
            displacement=np.linalg.norm(centres-np.linalg.inv(saved[test])[:,:3,3],axis=1)
            metrics[name]['reproduction_median_centre_difference_m']=float(np.median(displacement))
            metrics[name]['reproduction_max_pose_element_difference']=float(np.abs(poses[test]-saved[test]).max())
        print('[CONVERGENCE]',round_index,metrics[name],flush=True)

    _,localization=localize_heldout_cameras(model,cameras,gray,
        dict(meta,intrinsics=pose_intrinsics(meta).tolist()),train,test,initial,saved,
        rounds=budgets[-1],observer=observe,sampling=args.sampling)
    for name,version in versions.items():
        if getattr(model,name)._version!=version:raise RuntimeError(f'Frozen scene changed: {name}')
    if len(tables)!=len(budgets):raise RuntimeError('A requested localization budget had no supported round')
    previews=[]
    for frame in next(iter(images.values())):
        previews.append(panel(frame,[bgr8(cameras[frame].image),*[images[name][frame] for name in tables]],
            ['Ground truth',*[f'{n} rounds' for n in budgets]]))
    write_image(out/'render.jpg',np.vstack(previews))
    del model,gray;torch.cuda.empty_cache()
    reprojection=evaluate_lidar_reprojections(out,meta,train,test,tables,
        labels={f'round_{n:02d}':f'{n} rounds' for n in budgets})
    report=dict(source_run=str(root),budgets=budgets,rendering=metrics,localization=localization,
        sampling=args.sampling,
        reprojection=reprojection,seconds=perf_counter()-started,
        frozen_scene_version_counters_unchanged=True,train_poses_unchanged=True,
        full_native_pngs=True,
        protocol='One frozen checkpoint, same interpolation prior and factor; snapshots of one solve at fixed round budgets. Sampling policy explicitly recorded. Independent train-photo-colored LiDAR clouds, same heldout/common-mask scoring. Original poses and scores preserved.',
        interpretation='Convergence diagnostic only. No field training; changes here are heldout localization, not training-camera BA improvements. Apply any protocol change uniformly to all controls before formal comparison.')
    (out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
