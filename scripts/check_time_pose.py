"""Native integration check of analytic time BA on an immutable saved field."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.config import cfg
from src.dataloader.data_pack import DataPack
from src.geosvr_ba import GeoSVColor, set_camera_pose
from src.sparse_voxel_model import SparseVoxelModel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    reference = args.reference.resolve()
    base = json.loads((reference/'run.json').read_text())
    meta = json.loads((reference/'input_manifest.json').read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    cfg.merge_from_file(str(reference/'geosvr/config.yaml'))
    pack = DataPack(cfg.data, cfg.model.white_background)
    model = SparseVoxelModel(cfg.model)
    model.load_iteration(base['final_iteration'])
    versions = {name: getattr(model, name)._version for name in ('_geo_grid_pts', '_sh0', '_shs')}
    settings = dict(base['settings'], pose_parameterization='extrinsic-time', heldout_rounds=1)
    scene = GeoSVColor(dict(metadata=meta, output=str(args.output), steps=base['final_iteration'], settings=settings))
    scene.initialize(pack); scene.bind_model(model)
    before = [value.clone() for value in (scene.origins, scene.directions, scene.ranges)]
    for iteration in (1000, 1500):
        scene.update_poses(model, pack, iteration)
    state = scene.pose_parameterization.state_dict()
    scene.pose_parameterization.load_state_dict(state)
    np.testing.assert_allclose(scene.pose_parameterization.compose(), scene.poses, atol=1e-10)
    train_before = scene.poses[scene.train_ids].copy()
    extrinsic_before = state['extrinsic'].copy()
    scene.finalize(model, pack)
    np.testing.assert_array_equal(train_before, scene.poses[scene.train_ids])
    np.testing.assert_array_equal(extrinsic_before, scene.pose_parameterization.state['extrinsic'])
    assert all(torch.equal(a, b) for a, b in zip(before, (scene.origins, scene.directions, scene.ranges)))
    assert all(getattr(model, name)._version == version for name, version in versions.items())
    result = dict(status='passed', geometry_and_color_unchanged=True, physical_lidar_rays_unchanged=True,
        heldout_train_cameras_and_extrinsic_fixed=True, analytic_ba_blocks=2, camera_time_state_roundtrip=True)
    (args.output/'check.json').write_text(json.dumps(result, indent=2)+'\n')
    print(result, flush=True)


if __name__ == '__main__':
    main()
