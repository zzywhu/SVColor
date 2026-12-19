import json
from src.easycolor_visualization import native_command
def test_native_launcher_ignores_cached_lidar_overlays(tmp_path):
    for name in ("lidar_trajectories.txt", "lidar_rotations.txt"):
        (tmp_path / name).touch()
    command = native_command("/viewer", tmp_path)
    assert "--lidar-trajectories" not in command and "--lidar-rotations" not in command
    assert "--pose-init" in command and "--pose-final" in command
    (tmp_path / "manifest.json").write_text(json.dumps({"groups": {"initial": "Perturbed initial LiDAR"}}))
    updated = native_command("/viewer", tmp_path)
    assert updated[updated.index("--initial-label") + 1] == "Perturbed initial camera poses"


def test_display_clouds_can_be_capped_explicitly(tmp_path):
    command = native_command('/viewer', tmp_path, max_display_points=3000000)
    assert command[-2:] == ['--max-display-points', '3000000']


def test_display_cache_sampling_preserves_xyz_and_filters_in_source_camera(tmp_path):
    import numpy as np
    from src.colored_cloud import POINT,header,read_cloud
    from src.viewer_cloud_cache import display_cloud
    data=np.zeros(100,dtype=POINT)
    data['xyz'][:,0]=100.+np.arange(100)*.031
    data['xyz'][:,2]=np.linspace(1,50,100)
    data['rgb']=0xff123456
    source=tmp_path/'source.pcd';source.write_bytes(header(len(data))+data.tobytes())
    pose=np.eye(4)[None];pose[0,0,3]=-100
    report=display_cloud(source,tmp_path/'display.pcd',12,poses=pose,
        policy=dict(depth_min=.5,depth_max=80.,coloring_max_range=30.))
    output=read_cloud(tmp_path/'display.pcd')
    expected=data[::9]
    q=expected['xyz']-[100,0,0]
    expected=expected[(q*q).sum(1)<=30**2]
    np.testing.assert_array_equal(output,expected)
    assert report['points']>len(output) and len(output)<=12


def test_camera_line_width_is_forwarded_and_range_checked(tmp_path):
    import pytest
    from src.easycolor_visualization import main

    command = native_command('/viewer', tmp_path, camera_line_width=4.5)
    assert command[command.index('--camera-line-width') + 1] == '4.5'
    for invalid in ('0', '10.1', 'nan'):
        with pytest.raises(SystemExit) as error:
            main(['--build-only', '--camera-line-width', invalid])
        assert error.value.code == 2


def test_completed_rig_viewer_does_not_require_stage1_checkpoint(tmp_path, monkeypatch):
    from src import easycolor_visualization as viewer
    run = tmp_path/'run'
    run.mkdir()
    for name in ('hook.json', 'rig.npz', 'DONE'):
        (run/name).touch()
    monkeypatch.setattr(viewer, 'prepare_rig_display', lambda root, cache, points, rebuild, field: (root, points, field))
    assert viewer.prepare_inputs(run, tmp_path/'cache') == (run.resolve(), 0, None)
    extra = tmp_path/'layered.pcd'
    extra.touch()
    assert viewer.prepare_inputs(run, tmp_path/'cache', field_cloud=extra) == (run.resolve(), 0, extra)
