"""Filesystem provenance checks, independent of native model/Torch serialization."""
from copy import deepcopy
import json
import os

import pytest

from src.geosvr_recovery import training_lineage


def write_run(path,record):
    (path/'geosvr/checkpoints').mkdir(parents=True)
    (path/'run.json').write_text(json.dumps(record))


def link_checkpoint(source,destination,iteration):
    for suffix in ('model','optim','svcolor'):
        path=source/'geosvr/checkpoints'/f'iter{iteration:06d}_{suffix}.pt'
        path.write_bytes(suffix.encode())
        os.link(path,destination/'geosvr/checkpoints'/path.name)


def records(tmp_path):
    root=tmp_path/'root';resume=tmp_path/'resume';tail=tmp_path/'tail'
    original=dict(start_iteration=0,final_iteration=20000,training_updates=20000,
        status='failed',pose_sha256='identical-input',train_frames=[1,2],heldout_frames=[0],
        schedule_steps=20000,color_layout='voxel',camera_pixels='opencv',
        settings=dict(lidar_weight=.002,map_lr_decay=None))
    recovered=dict(deepcopy(original),start_iteration=10000,training_updates=10000,
        status='complete',prefix_run=str(root),restored_training_state=True,restore_overrides={})
    suffix=dict(deepcopy(recovered),start_iteration=18000,training_updates=2000,prefix_run=str(resume),
        settings=dict(lidar_weight=.002,map_lr_decay=1.),restore_overrides=dict(map_lr_decay=1.))
    for path,record in ((root,original),(resume,recovered),(tail,suffix)):write_run(path,record)
    link_checkpoint(root,resume,10000);link_checkpoint(resume,tail,18000)
    return root,resume,tail,suffix


def test_nested_recovery_counts_used_prefix_once(tmp_path):
    _,_,tail,record=records(tmp_path)
    chain=training_lineage(tail,record)
    assert [item['used_updates'] for item in chain]==[2000,8000,10000]
    assert sum(item['used_updates'] for item in chain)==20000
    assert chain[-1]['status']=='failed'  # Its complete saved prefix is still usable.


def test_missing_optimizer_or_model_only_resume_cannot_claim_full_budget(tmp_path):
    _,_,tail,record=records(tmp_path)
    (tail/'geosvr/checkpoints/iter018000_optim.pt').unlink()
    with pytest.raises(ValueError,match='exact source optim'):
        training_lineage(tail,record)
    record['restored_training_state']=False
    with pytest.raises(ValueError,match='model-only'):
        training_lineage(tail,record)


def test_camera_and_policy_changes_require_matching_declared_ancestry(tmp_path):
    _,_,tail,record=records(tmp_path)
    record['camera_pixels']='legacy'
    with pytest.raises(ValueError,match='camera model'):
        training_lineage(tail,record)
    record['camera_pixels']='opencv'
    record['settings']['lidar_weight']=0.
    with pytest.raises(ValueError,match='lidar_weight'):
        training_lineage(tail,record)
    record['settings']['lidar_weight']=.002
    record['restore_overrides']['map_lr_decay']=.1
    with pytest.raises(ValueError,match='inconsistent ancestry'):
        training_lineage(tail,record)
