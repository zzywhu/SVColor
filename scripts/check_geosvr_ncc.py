"""Native GPU integration check of NCC camera BA and frozen-field query localization."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.config import cfg
from src.dataloader.data_pack import DataPack
from src.geosvr_ba import GeoSVColor
from src.sparse_voxel_model import SparseVoxelModel


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();root=args.reference.resolve()
    record=json.loads((root/'run.json').read_text());meta=json.loads((root/'input_manifest.json').read_text())
    args.output.mkdir(parents=True,exist_ok=False)
    cfg.merge_from_file(str(root/'geosvr/config.yaml'))
    pack=DataPack(cfg.data,cfg.model.white_background)
    model=SparseVoxelModel(cfg.model);model.load_iteration(record['final_iteration'])
    settings=dict(record['settings'],pose_photo='ncc',pose_backend='pairwise',pose_safeguard='off',heldout_rounds=1)
    scene=GeoSVColor(dict(metadata=meta,settings=settings,output=str(args.output),steps=record['final_iteration']))
    scene.initialize(pack);scene.bind_model(model)
    params=[v.detach().clone() for v in (model._geo_grid_pts,model._sh0,model._shs)]
    lidar=[v.clone() for v in (scene.origins,scene.directions,scene.ranges)]
    scene.update_poses(model,pack,1000)
    event=json.loads((args.output/'pose_updates.jsonl').read_text().splitlines()[-1])
    assert event.get('pose_photo')=='ncc' and event['patch_samples']==49,event
    assert event['patches']>100 and any(v['accepted'] for v in event['history']),event
    assert all(torch.equal(a,b) for a,b in zip(params,(model._geo_grid_pts,model._sh0,model._shs)))
    assert all(torch.equal(a,b) for a,b in zip(lidar,(scene.origins,scene.directions,scene.ranges)))
    train=scene.poses[scene.train_ids].copy()
    scene.finalize(model,pack)
    np.testing.assert_array_equal(train,scene.poses[scene.train_ids])
    assert all(torch.equal(a,b) for a,b in zip(params,(model._geo_grid_pts,model._sh0,model._shs)))
    query=json.loads((args.output/'heldout_pose.json').read_text())
    assert query['supported_frames']==len(scene.test_ids),query
    report=dict(status='passed',patches=event['patches'],samples_per_patch=49,ba_seconds=event['seconds'],
        accepted_lm_steps=sum(v['accepted'] for v in event['history']),sh_rays=event['sh_rays'],
        heldout_supported=query['supported_frames'],map_and_physical_lidar_frozen_during_camera_ba=True,
        training_cameras_frozen_during_query_localization=True)
    (args.output/'check.json').write_text(json.dumps(report,indent=2)+'\n');print(report,flush=True)


if __name__=='__main__':main()
