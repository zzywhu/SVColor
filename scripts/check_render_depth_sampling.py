"""Compare BA samplers on a frozen native checkpoint, without optimizer updates.

Run using the recorded GeoSVR worker environment (native src/CUDA before repo).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.config import cfg
from src.dataloader.data_pack import DataPack
from src.geosvr_ba import GeoSVColor,depth_and_background,set_camera_pose
from src.shared_svraster_ba import grayscale_images,RenderedSurface
from src.surface_patch_pose import SurfacePatchPhoto
from src.corner_ray_pose import SH0RayField
from src.sh_pose_photo import SHPosePhoto
from src.sparse_voxel_model import SparseVoxelModel


@torch.no_grad()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();root=args.run.resolve();args.output.mkdir(parents=True,exist_ok=False)
    record=json.loads((root/'run.json').read_text())
    cfg.merge_from_file(str(root/'geosvr/config.yaml'));pack=DataPack(cfg.data,cfg.model.white_background)
    model=SparseVoxelModel(cfg.model);model.load_iteration(record['final_iteration'])
    scene=GeoSVColor(dict(metadata=json.loads((root/'input_manifest.json').read_text()),
        settings=dict(record['settings'],ba_sampling='rendered-depth'),output=str(args.output),steps=record['final_iteration']))
    scene.initialize(pack);scene.bind_model(model)
    state=torch.load(root/'geosvr/checkpoints'/f"iter{record['final_iteration']:06d}_svcolor.pt",
        map_location='cpu',weights_only=False)
    poses=np.asarray(state['poses'])[scene.train_ids]
    for camera,pose in zip(scene.train,poses):set_camera_pose(camera,pose)
    gray=grayscale_images(scene.train)
    geometry=[depth_and_background(model,c) for c in scene.train]
    depth=torch.stack([p[0] for p in geometry]);background=torch.stack([p[1] for p in geometry])
    model.freeze_vox_geo();field=SH0RayField(model,near=.02,far=40.)
    report=dict(status='passed',reference_run=str(root),checkpoint=record['final_iteration'],
        pose_source='saved checkpoint',map_optimizer_steps=0,pose_optimizer_steps=0,depth_convention='camera-Z metres')
    for mode in ('baseline','rendered-depth'):
        patch=SurfacePatchPhoto(None,gray,poses,scene.intrinsics,np.random.default_rng(3721+27000),
            centers=128,per_pair=24,surface_query=RenderedSurface(depth),
            **(dict(candidate_depths=depth) if mode=='rendered-depth' else {}))
        photo=SHPosePhoto(field,scene.train,poses,depth,gray,scene.intrinsics,
            np.random.default_rng(3721+3*27000),.25,background=background,sample_rendered_depth=mode=='rendered-depth')
        a,b=patch.a[::5].cpu().numpy(),patch.b[::5].cpu().numpy()
        keys=np.unique(np.column_stack((np.r_[a,b],np.r_[patch.groups,patch.groups])),axis=0)
        groups=np.bincount(keys[:,0],minlength=len(poses))
        if mode=='rendered-depth':
            ids=patch.a.cpu().numpy();xyz=patch.xyz.cpu().numpy()
            q=np.einsum('nij,nj->ni',poses[ids,:3,:3],xyz)+poses[ids,:3,3]
            xy=np.rint(q[:,:2]/q[:,2:]*scene.intrinsics.diagonal()[:2]+scene.intrinsics[:2,2]).astype(int)
            z=depth[ids,xy[:,1],xy[:,0]]
            assert (torch.isfinite(z)&(z>0)&(z<=30)).all()
            z=depth[photo.ids,photo.pixels[:,1],photo.pixels[:,0]]
            assert (torch.isfinite(z)&(z>0)&(z<=30)).all()
            assert not hasattr(patch,'normalization_scale') and not hasattr(photo,'normalization_scale')
        report[mode]=dict(patches=patch.patch_count,sh_rays=len(photo.ids),
            cameras_with_six_groups=int((groups>=6).sum()),total_cameras=len(poses),
            unsupported_frames=scene.train_ids[groups==0].tolist())
    (args.output/'check.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
