import json
import sys

import numpy as np
import pytest

from scripts import train_density_rig as rig
from src.dataloader.pose_inputs import write_camera_table


@pytest.mark.parametrize('args,expected', [
    ([], (0, 1)),
    (['--scale', '2'], (0, 2)),
    (['--lidar-scale', '0'], (0, 1)),
    (['--camera-scale', '0'], (0, 0)),
    (['--lidar-scale', '0', '--camera-scale', '2'], (0, 2)),
])
def test_scales(monkeypatch, capsys, args, expected):
    monkeypatch.setattr(sys, 'argv', ['train', '--dry-run', *args])
    rig.main()
    options = json.loads(capsys.readouterr().out)
    assert (options['lidar_scale'], options['camera_scale']) == expected
    assert options['independent_camera_input']


@pytest.mark.parametrize('args', [['--lidar-scale', 'nan'], ['--lidar-scale', '0.5'], ['--camera-scale', '-1'],
                                  ['--scale', '1', '--camera-scale', '2']])
def test_invalid_scales(monkeypatch, args):
    monkeypatch.setattr(sys, 'argv', ['train', '--dry-run', *args])
    with pytest.raises(SystemExit) as exc:
        rig.main()
    assert exc.value.code == 2


@pytest.mark.parametrize('args,scale,ms', [
    (['--scale','0'],0,0), ([],1,10), (['--scale','2'],2,20),
    (['--scale','3'],3,30), (['--scale','4'],4,40), (['--scale','5'],5,50),
    (['--camera-scale','0.5'],.5,5),
    (['--scale','0','--time-jitter-ms','150'],0,150),
    (['--scale','4','--time-jitter-ms','200'],4,200),
    (['--camera-scale','3','--time-jitter-ms','0'],3,0)])
def test_formal_rig_jitter_options(monkeypatch, capsys, args, scale, ms):
    monkeypatch.setattr(sys,'argv',['train','--dry-run',*args])
    rig.main()
    spec=json.loads(capsys.readouterr().out)
    assert spec['time_jitter_ms']==ms
    assert spec['mount_translation_cm']==10*scale
    assert spec['mount_rotation_deg']==scale
    assert not {"trajectory_tie", "trajectory_association", "rig_trajectory"} & spec.keys()
    assert spec["rotation_axis_tilt_deg"] == 10. and spec["camera_only_ba"]


def test_optical_axis_and_timing_by_default(monkeypatch, capsys):
    from src.pose_perturbation import camera_noise_plan
    expected = camera_noise_plan(10, 100)
    assert camera_noise_plan(10) == expected
    monkeypatch.setattr(sys, 'argv', ['train', '--dry-run', '--geometry-only','--camera-scale','10'])
    rig.main()
    spec=json.loads(capsys.readouterr().out)
    assert all(spec[k] == v for k, v in expected.items())
    assert spec['camera_only_ba'] and spec['geometry_steps'] == 10_000
    assert not {'time_correction_sigma_s','trajectory_tie','mount_initialization','tie_initial_weights'} & spec.keys()
    with pytest.raises(ValueError):
        camera_noise_plan(10, -100)


@pytest.mark.parametrize('dt', [.5, 1/3, .1, 1/30])
def test_ordered_clock_uses_same_noise_across_scales(dt):
    from src.pose_perturbation import jitter_exposures
    stamps=np.arange(270)*dt+946685438.
    bounds=stamps[[0,-1]]
    shifted,_=jitter_exposures(stamps,bounds,250,3721)
    half,_=jitter_exposures(stamps,bounds,125,3721)
    assert np.all(np.diff(shifted)>0)
    assert shifted[0]>=bounds[0] and shifted[-1]<=bounds[-1]
    assert np.max(abs(shifted-stamps))<=.25
    np.testing.assert_allclose(half-stamps,(shifted-stamps)/2,atol=2e-7,rtol=0)
    np.testing.assert_array_equal(jitter_exposures(stamps,bounds,0,3721)[0],stamps)


def test_shared_axis_is_camera_relative_and_translation_is_preserved():
    from scipy.spatial.transform import Rotation
    from src.pose_perturbation import camera_noise_plan, perturbed_camera_mount
    nominal = np.eye(4)
    nominal[:3,:3] = Rotation.from_euler('xyz',[45,90,10],degrees=True).as_matrix()
    nominal[:3,3] = [.2,-.3,.5]
    old, _, old_shift = perturbed_camera_mount(nominal, camera_noise_plan(20, legacy_axis=True))
    new, axis, shift = perturbed_camera_mount(nominal, camera_noise_plan(20))
    np.testing.assert_array_equal(shift, old_shift)
    np.testing.assert_array_equal(new[:3,3], old[:3,3])
    np.testing.assert_allclose(np.linalg.norm(shift), 2.)
    relative = Rotation.from_matrix(nominal[:3,:3].T @ new[:3,:3])
    np.testing.assert_allclose(relative.as_rotvec(), axis*np.deg2rad(20.))
    assert np.degrees(np.arccos(axis[2])) == pytest.approx(10.)
    assert np.degrees(np.arccos(nominal[:3,2] @ new[:3,2])) == pytest.approx(3.45588214)
    half, other_axis, other_shift = perturbed_camera_mount(np.eye(4), camera_noise_plan(10))
    np.testing.assert_array_equal(other_axis, axis)
    np.testing.assert_array_equal(2*other_shift, shift)
    np.testing.assert_allclose(half[:3,:3] @ half[:3,:3], relative.as_matrix())


def test_jitter_is_in_exposure_clock_not_image_ids(tmp_path):
    from src.easycolor_calibration import calibration_path
    from src.rig_initialization import fit_shared_camera_to_body,interpolate_body_poses
    from src.dataloader.reader_easycolor import calibration_parameters,read_trajectory
    from scipy.spatial.transform import Rotation
    import yaml
    (tmp_path/'all_image').mkdir()
    stamps=np.arange(1,5.)
    for t in stamps:
        (tmp_path/f'all_image/{t}.png').touch()
    np.savetxt(tmp_path/'lidar_poses.txt',[[0,0,0,0,0,0,0,1],[5,5,1,0,0,0,1,0]])
    times,body=read_trajectory(tmp_path/'lidar_poses.txt')
    calibration=calibration_path(tmp_path)
    truth=np.linalg.inv(calibration_parameters(yaml.safe_load(calibration.read_text()))[2])
    for scale,ms in [(0,0),(0,200),(4,None),(4,0),(4,200)]:
        out=tmp_path/f'{scale}_{ms}'
        rig.prepare_camera_input(tmp_path,calibration,out,scale,time_jitter_ms=ms)
        q=np.load(out/'exposure_times.npy')
        np.testing.assert_array_equal(np.loadtxt(out/'pose_input.txt')[:,1],stamps)
        assert np.any(q!=stamps)==bool(10*scale if ms is None else ms)
        seed=np.load(out/'poses.npy')
        mount,_=fit_shared_camera_to_body(times,body,q,seed,np.arange(len(q)))
        if scale:
            report = json.loads((out/'perturbation.json').read_text())
            vector = Rotation.from_matrix(truth[:3,:3].T @ mount[:3,:3]).as_rotvec()
            np.testing.assert_allclose(vector/np.deg2rad(scale), report['rotation_axis_camera'], atol=1e-7)
            assert report['rotation_axis_tilt_deg']==10.
        rot=Rotation.from_matrix(mount[:3,:3]@truth[:3,:3].T).magnitude()
        np.testing.assert_allclose(np.degrees(rot),scale,atol=1e-7)
        np.testing.assert_allclose(np.linalg.norm(mount[:3,3]-truth[:3,3]),.10*scale,atol=1e-8)
        np.testing.assert_allclose(np.linalg.inv(seed),interpolate_body_poses(times,body,q)@mount,atol=1e-8)


def test_camera_seed_uses_only_selected_images_and_own_noise(tmp_path):
    from src.easycolor_calibration import calibration_path
    (tmp_path/'pose').mkdir()
    (tmp_path/'all_image').mkdir()
    for t in [1, 3, 4]:
        (tmp_path/f'all_image/{t}.png').touch()
    camera = np.tile(np.eye(4), (5,1,1))
    camera[:,0,3] = np.arange(5) + 7
    write_camera_table(tmp_path/'pose/pose_init.txt',
                       [dict(timestamp=t, w2c=p) for t,p in enumerate(camera)])
    def seed(name, scale, offset):
        np.savetxt(tmp_path/'lidar_poses.txt', [[0,offset,0,0,0,0,0,1],[5,offset,3,0,0,0,0,1]])
        rig.prepare_camera_input(tmp_path, calibration_path(tmp_path), tmp_path/name, scale)
        return np.load(tmp_path/name/'poses.npy')
    clean = seed('clean', 0, 100)
    from src.dataloader.reader_easycolor import calibration_parameters
    from src.rig_initialization import camera_poses_from_lidar
    import yaml
    camera_body=calibration_parameters(yaml.safe_load(calibration_path(tmp_path).read_text()))[2]
    body=np.tile(np.eye(4),(2,1,1));body[:,0,3]=100;body[1,1,3]=3
    np.testing.assert_allclose(clean,camera_poses_from_lidar([0,5],body,[1,3,4],camera_body),atol=1e-8)
    assert not np.allclose(clean,camera[[1,3,4]])
    noisy = seed('noisy', 1, 100)
    assert not np.allclose(clean, noisy)
    moved_clean=seed('moved_clean',0,-100)
    moved=seed('moved',1,-100)
    np.testing.assert_allclose(np.linalg.inv(noisy)[:,:3,3]-np.linalg.inv(clean)[:,:3,3],
                               np.linalg.inv(moved)[:,:3,3]-np.linalg.inv(moved_clean)[:,:3,3],atol=1e-8)
