"""Frozen native-field check of planned shared-E cameras and full-RGB rollback."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.config import cfg
from src.dataloader.data_pack import DataPack
from src.geosvr_ba import GeoSVColor
from src.lookahead_pose import lookahead_set
from src.sparse_voxel_model import SparseVoxelModel


@torch.no_grad()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference',type=Path);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();root=args.reference.resolve();args.output.mkdir(parents=True,exist_ok=False)
    record=json.loads((root/'run.json').read_text());meta=json.loads((root/'input_manifest.json').read_text())
    cfg.merge_from_file(str(root/'geosvr/config.yaml'));pack=DataPack(cfg.data,cfg.model.white_background)
    model=SparseVoxelModel(cfg.model);model.load_iteration(record['final_iteration'])
    settings=dict(record['settings'],pose_update_policy='lookahead-rgb',camera_confidence='off')
    scene=GeoSVColor(dict(metadata=meta,settings=settings,output=str(args.output),steps=record['final_iteration']))
    scene.initialize(pack);scene.bind_model(model);scene.configure_schedule(model,cfg,1)
    params=[v.detach().clone() for v in (model._geo_grid_pts,model._sh0,model._shs)]
    rays=[v.clone() for v in (scene.origins,scene.directions,scene.ranges)]
    before=scene.poses.copy()
    # A deliberately small prospective set makes accidental shared-E motion of
    # excluded cameras visible. This check performs no map-training iterations.
    order=(np.arange(scene.steps)%100).tolist();original_order=order.copy()
    active,_,interval=lookahead_set(order,1000,scene.settings.pose_every,scene.steps,27000)
    scene.update_poses(model,pack,1000,camera_order=order)
    rows=[json.loads(v) for v in (args.output/'lookahead_rgb.jsonl').read_text().splitlines()]
    event=rows[-1];assert event['interval']==list(interval)
    assert event['frames']==scene.train_ids[active].tolist()
    assert event['accepted']>0 and len(event['rolled_back_frames'])>0
    for row in event['cameras']:
        if row['accepted']:assert row['candidate']<row['before']
        else:np.testing.assert_array_equal(scene.poses[row['frame']],before[row['frame']])
    inactive=np.setdiff1d(np.arange(len(before)),scene.train_ids[active])
    np.testing.assert_array_equal(scene.poses[inactive],before[inactive])
    assert all(torch.equal(a,b) for a,b in zip(params,(model._geo_grid_pts,model._sh0,model._shs)))
    assert all(torch.equal(a,b) for a,b in zip(rays,(scene.origins,scene.directions,scene.ranges)))
    assert scene.camera_confidence is None and order==original_order
    for i in range(len(scene.train_ids)):assert scene.select_map_camera(i,i)==i
    extrinsic,bodies=scene.pose_parameterization.decompose(scene.poses[scene.train_ids])
    np.testing.assert_allclose(extrinsic@bodies,scene.poses[scene.train_ids],atol=1e-12)
    report=dict(status='passed',planned_cameras=len(active),accepted=event['accepted'],
        rolled_back=event['rolled_back_frames'],rgb_before=event['rgb_before'],
        rgb_after_acceptance=event['rgb_accepted'],rgb_check_seconds=event['rgb_check_seconds'],
        cameras_outside_set_bitwise_fixed=True,map_and_lidar_parameters_unchanged=True,
        native_camera_order_unchanged=True,no_map_admission_filter=True,
        shared_extrinsic_composition='passed',native_pixel_size=meta['image_size'])
    (args.output/'check.json').write_text(json.dumps(report,indent=2)+'\n');print(report,flush=True)


if __name__=='__main__':main()
