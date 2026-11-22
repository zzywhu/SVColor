"""Native frozen-field check of gross-error BA, hard map admission and queries."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from src.config import cfg
from src.dataloader.data_pack import DataPack
from src.geosvr_ba import GeoSVColor
from src.hard_camera_filter import HardCameraFilter
from src.shared_svraster_ba import grayscale_images,localize_heldout_cameras
from src.sparse_voxel_model import SparseVoxelModel


@torch.no_grad()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference',type=Path);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();root=args.reference.resolve();args.output.mkdir(parents=True,exist_ok=False)
    record=json.loads((root/'run.json').read_text());meta=json.loads((root/'input_manifest.json').read_text())
    cfg.merge_from_file(str(root/'geosvr/config.yaml'));pack=DataPack(cfg.data,cfg.model.white_background)
    model=SparseVoxelModel(cfg.model);model.load_iteration(record['final_iteration'])
    settings=dict(record['settings'],camera_confidence='hard',pose_parameterization='extrinsic-body',pose_photo='gray',
        pose_backend='pairwise',pose_safeguard='off')
    scene=GeoSVColor(dict(metadata=meta,settings=settings,output=str(args.output),steps=record['final_iteration']))
    scene.initialize(pack);scene.bind_model(model)
    params=[v.detach().clone() for v in (model._geo_grid_pts,model._sh0,model._shs)]
    rays=[v.clone() for v in (scene.origins,scene.directions,scene.ranges)]
    scene.update_poses(model,pack,1000)
    event=json.loads((args.output/'pose_updates.jsonl').read_text().splitlines()[-1])
    diagnostic=json.loads((args.output/'camera_confidence_latest.json').read_text())
    assert any(row['accepted'] for row in event['history'] if row['phase']=='inlier_refinement')
    assert len(diagnostic['frames'])==len(scene.train_ids)
    assert 0<diagnostic['summary']['whitelisted']<len(scene.train_ids)
    assert diagnostic['summary']['fit_patch_rejected']>0
    assert all(torch.equal(a,b) for a,b in zip(params,(model._geo_grid_pts,model._sh0,model._shs)))
    assert all(torch.equal(a,b) for a,b in zip(rays,(scene.origins,scene.directions,scene.ranges)))
    original=scene.camera_confidence.state_dict()
    clone=HardCameraFilter(len(scene.train_ids),state=original)
    probe=HardCameraFilter(len(scene.train_ids),state=original)
    assert [clone.select(0) for _ in range(100)]==[probe.select(0) for _ in range(100)]
    excluded=int(np.flatnonzero(~scene.camera_confidence.whitelist)[0])
    assert excluded not in [scene.select_map_camera(i,excluded) for i in range(1000)]
    assert scene.select_map_neighbor(SimpleNamespace(nearest_id=[excluded]),scene.train,scene.train[excluded]) is None
    before=scene.poses.copy()
    localized,queries=localize_heldout_cameras(model,scene.all_cameras,grayscale_images(scene.all_cameras),
        dict(meta,intrinsics=scene.intrinsics.tolist()),scene.train_ids,scene.test_ids,scene.initial,scene.poses,
        rounds=1,hard_filter=True)
    np.testing.assert_array_equal(localized[scene.train_ids],before[scene.train_ids])
    assert queries['rounds'][0]['independently_supported_frames']==len(scene.test_ids)
    assert np.isfinite(localized).all()
    assert all(torch.equal(a,b) for a,b in zip(params,(model._geo_grid_pts,model._sh0,model._shs)))
    report=dict(status='passed',train_cameras=len(scene.train_ids),summary=diagnostic['summary'],
        map_and_physical_lidar_unchanged_by_ba=True,strict_source_and_neighbor_exclusion=True,
        rng_checkpoint_roundtrip=True,ba_seconds=event['seconds'],query_localization=queries,
        training_cameras_frozen_in_query_localization=True)
    (args.output/'check.json').write_text(json.dumps(report,indent=2)+'\n');print(report,flush=True)


if __name__=='__main__':main()
