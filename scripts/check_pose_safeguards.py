"""GPU integration check of camera motion priors and independent validation."""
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    reference = args.reference.resolve()
    base = json.loads((reference/'run.json').read_text())
    meta = json.loads((reference/'input_manifest.json').read_text())
    args.output.mkdir(parents=True,exist_ok=False)
    cfg.merge_from_file(str(reference/'geosvr/config.yaml'))
    pack = DataPack(cfg.data,cfg.model.white_background)
    model = SparseVoxelModel(cfg.model); model.load_iteration(base['final_iteration'])
    versions = {name:getattr(model,name)._version for name in ('_geo_grid_pts','_sh0','_shs')}
    settings = dict(base['settings'],pose_parameterization='extrinsic-body',pose_safeguard='both',heldout_rounds=1)
    scene = GeoSVColor(dict(metadata=meta,output=str(args.output),steps=base['final_iteration'],settings=settings))
    scene.initialize(pack); scene.bind_model(model)
    rays = [value.clone() for value in (scene.origins,scene.directions,scene.ranges)]
    for iteration in (1000,1500):
        scene.update_poses(model,pack,iteration)
    poses_before = scene.poses[scene.train_ids].copy()
    extrinsic_before,_ = scene.pose_parameterization.decompose(poses_before)
    scene.finalize(model,pack)
    np.testing.assert_array_equal(poses_before,scene.poses[scene.train_ids])
    np.testing.assert_array_equal(extrinsic_before,scene.pose_parameterization.decompose(scene.poses[scene.train_ids])[0])
    assert all(torch.equal(a,b) for a,b in zip(rays,(scene.origins,scene.directions,scene.ranges)))
    assert all(getattr(model,name)._version == version for name,version in versions.items())
    records = [json.loads(line) for line in (args.output/'pose_updates.jsonl').read_text().splitlines()]
    assert all(row['validation_patches'] > 0 and row['relative_edges'] > 0 for row in records)
    assert any(step['accepted'] for row in records for step in row['history'])
    detail = [json.loads(line) for line in (args.output/'pose_frame_updates.jsonl').read_text().splitlines()]
    assert all(len(row['frames']) == len(scene.train_ids) for row in detail)
    result = dict(status='passed',field_and_physical_lidar_unchanged=True,heldout_train_poses_and_extrinsic_fixed=True,
        analytic_prior_and_independent_validation=True,ba_blocks=len(records),
        checked_frames_per_block=len(scene.train_ids),
        rejected_trials_per_block=[len(row['validation_rolled_back_frames']) for row in records])
    (args.output/'check.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result,flush=True)


if __name__ == '__main__':
    main()
