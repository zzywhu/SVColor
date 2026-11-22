"""Frozen, final-pose-trained GeoSVR field: diagnostic for raw-camera pose BA.

This is a solver diagnostic with a good reference field, not the from-scratch
joint-BA experiment. Only raw-pose reprojection scores are used for pose quality.
"""
import argparse
import json
from pathlib import Path

import torch

from src.config import cfg
from src.dataloader.data_pack import DataPack
from src.geosvr_ba import GeoSVColor
from src.sparse_voxel_model import SparseVoxelModel
from src.shared_svraster_eval import evaluate_lidar_reprojections


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input_run', type=Path)
    parser.add_argument('--reference-run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    cfg.merge_from_file(str(args.input_run.resolve()/'geosvr/config.yaml'))
    cfg.model.model_path = str(args.reference_run.resolve()/'geosvr')
    pack = DataPack(cfg.data, cfg.model.white_background)
    record = json.loads((args.input_run/'hooks.json').read_text())
    record.update(output=str(out),steps=20000)
    record['settings'].update(pose_enabled=True,lidar_weight=0.)
    scene = GeoSVColor(record)
    scene.initialize(pack)
    model = SparseVoxelModel(cfg.model)
    model.load_iteration(20000)
    scene.bind_model(model)
    for iteration in (4000,5500,7000,8500):
        scene.update_poses(model,pack,iteration)
    scene.finalize(model,pack)
    with torch.no_grad():
        report = evaluate_lidar_reprojections(out,scene.meta,scene.train_ids,scene.test_ids,
            dict(easycolor_initial=scene.initial,candidate=scene.poses))
    report.update(experiment='Frozen reference-field solver diagnostic; field trained using dataset final poses',
                  reference_run=str(args.reference_run.resolve()), input_poses='Raw pose_init; no track')
    (out/'evaluation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__ == '__main__':
    main()
