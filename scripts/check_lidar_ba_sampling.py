"""Native frozen-field validation of independently LiDAR-supported BA sampling."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.config import cfg
from src.dataloader.data_pack import DataPack,compute_iter_idx
from src.geosvr_ba import GeoSVColor,depth_and_background,set_camera_pose
from src.shared_svraster_ba import RenderedSurface,grayscale_images
from src.surface_patch_pose import SurfacePatchPhoto
from src.corner_ray_pose import SH0RayField
from src.sh_pose_photo import SHPosePhoto
from src.sparse_voxel_model import SparseVoxelModel


@torch.no_grad()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference',type=Path);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--iteration',type=int,help='Frozen model checkpoint; never runs map optimizer steps')
    parser.add_argument('--checkpoint-poses',action='store_true',help='Probe the saved camera poses as well as the saved field, without restoring an optimizer')
    args=parser.parse_args();root=args.reference.resolve();args.output.mkdir(parents=True,exist_ok=False)
    record=json.loads((root/'run.json').read_text());meta=json.loads((root/'input_manifest.json').read_text())
    cfg.merge_from_file(str(root/'geosvr/config.yaml'));pack=DataPack(cfg.data,cfg.model.white_background)
    iteration=args.iteration or record['final_iteration']
    model=SparseVoxelModel(cfg.model);model.load_iteration(iteration)
    settings=dict(record['settings'],ba_sampling='lidar-supported')
    scene=GeoSVColor(dict(metadata=meta,settings=settings,output=str(args.output),steps=record['final_iteration']))
    scene.initialize(pack);scene.bind_model(model);scene.configure_schedule(model,cfg,1)
    sidecar=None
    if args.checkpoint_poses:
        sidecar=torch.load(root/'geosvr/checkpoints'/f'iter{iteration:06d}_svcolor.pt',map_location='cpu',weights_only=False)
        scene.poses=np.asarray(sidecar['poses']).copy()
        for camera,pose in zip(scene.all_cameras,scene.poses):set_camera_pose(camera,pose)
    probe=min(iteration,scene.steps-scene.settings.pose_stop_margin) if args.checkpoint_poses else 1000
    params=[v.detach().clone() for v in (model._geo_grid_pts,model._sh0,model._shs)]
    rays=[v.clone() for v in (scene.origins,scene.directions,scene.ranges)]
    gray=grayscale_images(scene.train)
    geometry=[depth_and_background(model,camera) for camera in scene.train]
    depths=torch.stack([p[0] for p in geometry]);background=torch.stack([p[1] for p in geometry])
    baseline=SurfacePatchPhoto(None,gray,scene.poses[scene.train_ids],scene.intrinsics,
        np.random.default_rng(scene.settings.seed+probe),centers=scene.settings.patch_centers,
        per_pair=scene.settings.patch_per_pair,surface_query=RenderedSurface(depths))
    baseline_photo=SHPosePhoto(SH0RayField(model,near=.02,far=40.),scene.train,scene.poses[scene.train_ids],
        depths,gray,scene.intrinsics,np.random.default_rng(scene.settings.seed+3*probe),scene.settings.sh_weight,
        background=background)
    baseline_counts=dict(patches=baseline.patch_count,sh_rays=len(baseline_photo.ids))
    del baseline,baseline_photo,depths,background,geometry
    order=list(sidecar['camera_order']) if sidecar is not None else compute_iter_idx(len(scene.train_ids),scene.steps)
    saved=order.copy()
    scene.update_poses(model,pack,probe,camera_order=order)
    event=json.loads((args.output/'pose_updates.jsonl').read_text().splitlines()[-1])
    if 'skipped' in event:raise RuntimeError(event)
    diagnostic=event['ba_sampling'];rgb=event['lookahead_rgb']
    assert diagnostic['mass_rays']>0 and diagnostic['return_mass_is_hard_gate'] is False
    assert diagnostic['patches']>0 and diagnostic['sh_rays']>0
    assert rgb['accepted']>0
    assert all(torch.equal(a,b) for a,b in zip(params,(model._geo_grid_pts,model._sh0,model._shs)))
    assert all(torch.equal(a,b) for a,b in zip(rays,(scene.origins,scene.directions,scene.ranges)))
    assert order==saved and scene.camera_confidence is None
    for i in range(len(scene.train_ids)):assert scene.select_map_camera(i,i)==i
    transform,bodies=scene.pose_parameterization.decompose(scene.poses[scene.train_ids])
    np.testing.assert_allclose(transform@bodies,scene.poses[scene.train_ids],atol=1e-12)
    ratios=dict(patches=diagnostic['patches']/baseline_counts['patches'],
        sh_rays=diagnostic['sh_rays']/baseline_counts['sh_rays'],
        weighted_patches=diagnostic['weighted_patch_equivalent']/baseline_counts['patches'],
        movable=len(diagnostic['ba_movable_frames'])/len(rgb['frames']))
    enough=(ratios['patches']>=.5 and ratios['sh_rays']>=.5 and ratios['weighted_patches']>=.3 and ratios['movable']>=.8)
    report=dict(status='passed' if enough else 'insufficient_coverage',bank=scene.sampling_bank.report,sampling=diagnostic,
        reference_checkpoint=iteration,probe_step=probe,pose_source='checkpoint' if args.checkpoint_poses else 'input',
        map_optimizer_steps=0,baseline_observations=baseline_counts,ratios_to_baseline=ratios,
        unsupported_planned_frames=sorted(set(rgb['frames'])-set(diagnostic['ba_movable_frames'])),
        admission_check='patch ratio>=0.5, SH ratio>=0.5, weighted patch ratio>=0.3, planned-camera coverage>=0.8',
        accepted=rgb['accepted'],ba_seconds=event['seconds'],map_and_physical_lidar_unchanged=True,
        shared_extrinsic_composition='passed',camera_order_unchanged=True,all_cameras_remain_map_eligible=True,
        focus={str(frame):dict(source_patches=diagnostic['source_patches'][i],groups=diagnostic['endpoint_groups'][i])
               for i,frame in enumerate(scene.train_ids) if frame==94 or 175<=frame<=185},
        peak_cuda_memory_gb=torch.cuda.max_memory_allocated()/1024**3)
    (args.output/'check.json').write_text(json.dumps(report,indent=2)+'\n');print(report,flush=True)
    if not enough:raise RuntimeError('Sampling remains under-supported; do not start long training')


if __name__=='__main__':main()
