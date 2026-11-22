"""Protect the promoted profile, historical controls and prepare-only boundary."""
import json
from pathlib import Path
import sys

import pytest
import yaml

from src import geosvr_training as training


def test_supported_profile_and_historical_control_are_distinct():
    _, official = training.parse_options([], formal=True)
    assert (official.scene_steps, official.camera_pixels, official.color_layout) == (30000, 'opencv', 'voxel')
    assert (official.pose_start, official.pose_every, official.pose_stop_margin) == (1000, 500, 3000)
    assert official.heldout_rounds == 12 and official.sh_warmup == 0
    assert official.map_lr_decay is None and official.lidar_weight == .002
    assert official.schedule == 'legacy' and not official.fixed_pose
    assert official.pose_photo == 'gray'
    assert official.pose_parameterization == 'extrinsic-body' and official.camera_confidence == 'off'
    assert official.pose_update_policy=='lookahead-rgb' and official.ba_sampling=='baseline'
    assert official.ba_sh_weight==.25
    _, experiment = training.parse_options([])
    assert experiment.pose_start is None and experiment.camera_pixels is None
    assert experiment.heldout_rounds == 4


def test_yaml_overrides_and_invalid_keys(tmp_path):
    path = tmp_path/'profile.yaml'
    path.write_text(yaml.safe_dump(dict(scene_steps=20000, pose_every=1000, extra_checkpoints=[18000])))
    _, options = training.parse_options(['--config', str(path), '--pose-every', '500'], formal=True)
    assert options.scene_steps == 20000 and options.pose_every == 500
    assert options.pose_start == 1000 and options.camera_pixels == 'opencv' and options.heldout_rounds == 12
    assert options.extra_checkpoints == [18000]
    path.write_text('pose_evrey: 500\n')
    with pytest.raises(SystemExit):
        training.parse_options(['--config', str(path)], formal=True)


def test_hard_filter_formal_entry_validates_before_any_preparation(capsys):
    training.main(['--dry-run','--camera-confidence','hard','--pose-update-policy','baseline'],formal=True)
    values=json.loads(capsys.readouterr().out)
    assert values['camera_confidence']=='hard' and values['pose_parameterization']=='extrinsic-body'
    with pytest.raises(SystemExit):
        training.main(['--dry-run','--camera-confidence','hard','--pose-update-policy','baseline','--pose-parameterization','extrinsic-time'],formal=True)


def test_lookahead_entry_requires_the_unfiltered_shared_extrinsic_control(capsys):
    training.main(['--dry-run','--pose-update-policy','lookahead-rgb'],formal=True)
    values=json.loads(capsys.readouterr().out)
    assert values['pose_update_policy']=='lookahead-rgb' and values['camera_confidence']=='off'
    with pytest.raises(SystemExit):
        training.main(['--dry-run','--pose-update-policy','lookahead-rgb','--camera-confidence','hard'],formal=True)


def test_lidar_sampling_control_preserves_the_promoted_profile(capsys):
    training.main(['--dry-run','--ba-sampling','lidar-supported'],formal=True)
    values=json.loads(capsys.readouterr().out)
    assert values['pose_update_policy']=='lookahead-rgb' and values['lidar_weight']==.002
    assert values['ba_sampling']=='lidar-supported' and values['scene_steps']==30000
    with pytest.raises(SystemExit):
        training.main(['--dry-run','--ba-sampling','lidar-supported','--pose-update-policy','baseline'],formal=True)


def test_baseline_default_preserves_explicit_rendered_depth_experiment(capsys):
    training.main(['--dry-run'],formal=True)
    values=json.loads(capsys.readouterr().out)
    assert values['ba_sampling']=='baseline' and values['pose_update_policy']=='lookahead-rgb'
    training.main(['--dry-run','--ba-sampling','rendered-depth'],formal=True)
    assert json.loads(capsys.readouterr().out)['ba_sampling']=='rendered-depth'
    with pytest.raises(SystemExit):
        training.main(['--dry-run','--ba-sampling','rendered-depth','--pose-update-policy','baseline','--pose-backend','shared-surface'],formal=True)


@pytest.mark.parametrize('ba_sh_weight',[.25,0.])
def test_prepare_only_writes_native_command_without_starting_worker(tmp_path, monkeypatch,ba_sh_weight):
    config = Path(training.ROOT/'cfg/svcolor.yaml').read_text()
    (tmp_path/'cfg').mkdir()
    (tmp_path/'cfg/svcolor.yaml').write_text(config)
    extension = tmp_path/'third_party/GeoSVR/cuda/svraster_cuda'
    extension.mkdir(parents=True)
    (extension/'_C_test.so').touch()
    image = tmp_path/'0.png'
    image.write_bytes(b'native RGB content')
    pose = tmp_path/'pose_init.txt'
    pose.write_text('unchanged input pose\n')
    meta = dict(image_size=[750,750], frames=[dict(image=str(image)) for _ in range(9)])

    def export(source, calibration, poses, out, *, camera_pixels):
        assert camera_pixels == 'opencv' and poses == pose
        out.mkdir()
        (out/'easycolor_manifest.json').write_text(json.dumps(meta))
        return dict(images=9, pose_sha256='unchanged', camera_pixels=camera_pixels)

    def forbidden(*args, **kwargs):
        pytest.fail('Preparation must not start any worker')

    monkeypatch.setattr(training, 'ROOT', tmp_path)
    monkeypatch.setattr(training, 'prepare', lambda: {'test': True})
    monkeypatch.setattr(training, 'export', export)
    monkeypatch.setattr(training.subprocess, 'Popen', forbidden)
    out = tmp_path/'run'
    training.main(['--prepare-only', '--initial-pose', str(pose), '--output-dir', str(out),
                   '--ba-sh-weight',str(ba_sh_weight),
                   '--geosvr-python', sys.executable, '--cache-root', str(tmp_path/'cache')], formal=True)
    record = json.loads((out/'run.json').read_text())
    hook = json.loads((out/'hooks.json').read_text())
    assert record['status'] == 'prepared' and record['entry_profile'] == 'svcolor'
    assert record['train_frames'] == [1,2,3,4,5,6,7] and record['heldout_frames'] == [0,8]
    assert hook['settings']['heldout_rounds'] == 12
    assert hook['settings']['pose_every'] == 500
    assert hook['settings']['sh_weight']==ba_sh_weight and record['settings']['sh_weight']==ba_sh_weight
    assert '--sh_degree_init' not in record['command']
    assert record['command'][-2:] == ['--sche_mult', '1.5']
    assert (out/'input/mono_priors').resolve().is_relative_to(tmp_path/'cache')
    assert (out/'pose_init.txt').read_bytes() == pose.read_bytes()


def test_exact_resume_inherits_old_pixel_and_localization_protocol(tmp_path, capsys):
    run = tmp_path/'old'
    checkpoints = run/'geosvr/checkpoints'
    checkpoints.mkdir(parents=True)
    for suffix in ('model', 'optim', 'svcolor'):
        (checkpoints/f'iter010000_{suffix}.pt').touch()
    record = dict(settings=dict(pose_enabled=True, pose_start=4000, pose_every=1500, pose_stop_margin=500),
                  source=str(tmp_path/'Campus_obj'), initial_pose_source=str(tmp_path/'pose_init.txt'),
                  color_layout='voxel', final_iteration=20000, camera_pixels='legacy')
    (run/'run.json').write_text(json.dumps(record))
    (run/'input_manifest.json').write_text(json.dumps(dict(calibration_source=str(tmp_path/'calib.yaml'))))
    training.main(['--dry-run', '--restore-state', '--reference-run', str(run),
                   '--load-iteration', '10000'], formal=True)
    resolved = json.loads(capsys.readouterr().out)
    assert resolved['camera_pixels'] == 'legacy' and resolved['heldout_rounds'] == 4
    assert resolved['pose_every'] == 1500 and resolved['scene_steps'] == 10000
    assert resolved['ba_sh_weight']==.25


def test_ba_sh_control_is_explicit_and_rejects_invalid_weights(capsys):
    training.main(['--dry-run','--ba-sh-weight','0'],formal=True)
    resolved=json.loads(capsys.readouterr().out)
    assert resolved['ba_sh_weight']==0 and resolved['color_layout']=='voxel'
    assert resolved['pose_update_policy']=='lookahead-rgb' and resolved['ba_sampling']=='baseline'
    for value in ['-1','nan','inf']:
        with pytest.raises(SystemExit):training.main(['--dry-run','--ba-sh-weight',value],formal=True)
