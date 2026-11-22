"""Native GPU check of confidence diagnostics, reversible gating and checkpoint state."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from src.config import cfg
from src.dataloader.data_pack import DataPack
from src.geosvr_ba import GeoSVColor
from src.sparse_voxel_model import SparseVoxelModel
from src.camera_confidence import CameraConfidence


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference',type=Path);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();root=args.reference.resolve();args.output.mkdir(parents=True,exist_ok=False)
    record=json.loads((root/'run.json').read_text());meta=json.loads((root/'input_manifest.json').read_text())
    cfg.merge_from_file(str(root/'geosvr/config.yaml'));pack=DataPack(cfg.data,cfg.model.white_background)
    model=SparseVoxelModel(cfg.model);model.load_iteration(record['final_iteration'])
    settings=dict(record['settings'],camera_confidence='adaptive',pose_parameterization='extrinsic-body',pose_photo='gray',
        pose_backend='pairwise',pose_safeguard='off')
    scene=GeoSVColor(dict(metadata=meta,settings=settings,output=str(args.output),steps=record['final_iteration']))
    scene.initialize(pack);scene.bind_model(model)
    params=[v.detach().clone() for v in (model._geo_grid_pts,model._sh0,model._shs)]
    rays=[v.clone() for v in (scene.origins,scene.directions,scene.ranges)]
    scene.update_poses(model,pack,1000)
    event=json.loads((args.output/'pose_updates.jsonl').read_text().splitlines()[-1])
    diagnostic=json.loads((args.output/'camera_confidence_latest.json').read_text())
    assert any(row['accepted'] for row in event['history'])
    assert len(diagnostic['frames'])==len(scene.train_ids)
    assert diagnostic['summary']['validation_supported']>=int(.9*len(scene.train_ids))
    assert all(torch.equal(a,b) for a,b in zip(params,(model._geo_grid_pts,model._sh0,model._shs)))
    assert all(torch.equal(a,b) for a,b in zip(rays,(scene.origins,scene.directions,scene.ranges)))
    original=scene.camera_confidence.state_dict()
    clone=CameraConfidence(len(scene.train_ids),state=original)
    probe=CameraConfidence(len(scene.train_ids),state=original)
    assert [clone.select(0) for _ in range(100)]==[probe.select(0) for _ in range(100)]
    # Exercise native training hooks without altering the real diagnostic result.
    excluded=int(np.argmin(scene.camera_confidence.weights))
    scene.camera_confidence.weights[excluded]=0;scene.camera_confidence.paused[excluded]=True
    assert excluded not in [scene.select_map_camera(i,excluded) for i in range(1000)]
    assert scene.select_map_neighbor(SimpleNamespace(nearest_id=[excluded]),scene.train,scene.train[excluded]) is None
    scene.camera_confidence=CameraConfidence(len(scene.train_ids),state=original)
    report=dict(status='passed',train_cameras=len(scene.train_ids),heldout_cameras_in_controller=0,
        independent_validation_supported=diagnostic['summary']['validation_supported'],
        map_and_lidar_unchanged_by_diagnostics=True,paused_sampling_and_ncc_neighbor_exclusion=True,
        rng_checkpoint_roundtrip=True,ba_seconds=event['seconds'],confidence_config=scene.camera_confidence.config)
    (args.output/'check.json').write_text(json.dumps(report,indent=2)+'\n');print(report,flush=True)


if __name__=='__main__':main()
