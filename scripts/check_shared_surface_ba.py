"""Real GeoSVR integration check of joint shared-surface camera/density BA."""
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
    args=parser.parse_args()
    root=args.reference.resolve()
    record=json.loads((root/'run.json').read_text())
    meta=json.loads((root/'input_manifest.json').read_text())
    args.output.mkdir(exist_ok=False,parents=True)
    cfg.merge_from_file(str(root/'geosvr/config.yaml'))
    pack=DataPack(cfg.data,cfg.model.white_background)
    model=SparseVoxelModel(cfg.model);model.load_iteration(record['final_iteration'])
    settings=dict(record['settings'],pose_backend='shared-surface',pose_parameterization='extrinsic-body',
                  pose_safeguard='off',heldout_rounds=1)
    scene=GeoSVColor(dict(metadata=meta,settings=settings,output=str(args.output),steps=record['final_iteration']))
    scene.initialize(pack);scene.bind_model(model)
    rays=[v.clone() for v in (scene.origins,scene.directions,scene.ranges)]
    color=[v.clone() for v in (model._sh0,model._shs)]
    bank=scene.surface_bank.state_dict()
    scene.update_poses(model,pack,1000)
    updates=[json.loads(line) for line in (args.output/'pose_updates.jsonl').read_text().splitlines()]
    if 'skipped' in updates[-1]:raise RuntimeError(updates[-1]['skipped'])
    assert updates[-1]['supported_cameras']>=int(len(scene.train_ids)*.95)
    assert updates[-1]['active_vertices']>0
    assert any(row['accepted'] for row in updates[-1]['history'])
    assert updates[-1]['accepted'] and updates[-1]['changed_vertices']>0,'Joint update rejected by independent checks'
    assert all(torch.equal(a,b) for a,b in zip(rays,(scene.origins,scene.directions,scene.ranges)))
    assert all(torch.equal(a,b) for a,b in zip(color,(model._sh0,model._shs)))
    assert np.array_equal(bank['indices'],scene.surface_bank.indices)
    train=scene.poses[scene.train_ids].copy()
    density=model._geo_grid_pts.detach().clone()
    scene.finalize(model,pack)
    np.testing.assert_array_equal(train,scene.poses[scene.train_ids])
    assert torch.equal(density,model._geo_grid_pts)
    report=dict(status='passed',physical_lidar_unchanged=True,official_sh_unchanged_by_ba=True,
        density_vertices_really_updated=updates[-1]['changed_vertices'],
        supported_train_cameras=updates[-1]['supported_cameras'],
        field_and_training_poses_unchanged_during_heldout=True,
        heldout_templates='Training RGB only',ba_seconds=updates[-1]['seconds'])
    (args.output/'check.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report,flush=True)


if __name__=='__main__':main()
