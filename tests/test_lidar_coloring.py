import numpy as np

from src.colored_cloud import read_cloud
from src.lidar_coloring import build_lidar_colored_clouds


def test_direct_lidar_coloring_preserves_xyz_uses_zbuffer_and_source_range(tmp_path, monkeypatch):
    import src.lidar_coloring as module
    trajectory=tmp_path/'lidar_poses.txt'
    xyz=np.array([[.04,0,2],[.06,0,3],[25,0,22]],np.float32)
    monkeypatch.setattr(module,'load_world_scans',lambda *_, **kwargs:(np.array([0.]),{trajectory:[xyz]}))
    image=np.array([[[11,22,33],[44,55,66]]],np.uint8)
    monkeypatch.setattr(module,'read_image',lambda *_, **kwargs:image)
    meta=dict(source=str(tmp_path),frames=[dict(timestamp=0.)],image_size=[2,1],intrinsics=np.eye(3).tolist(),distortion=[0]*5)
    report=build_lidar_colored_clouds(tmp_path,meta,dict(initial=np.eye(4)[None]),[0],
        dict(depth_min=.5,depth_max=80.))['initial']
    cloud=read_cloud(tmp_path/'initial.pcd')
    # Nearest point is retained at its fractional original XYZ, not snapped to [0,0,2].
    np.testing.assert_array_equal(cloud['xyz'],xyz[:1])
    assert cloud['rgb'][0]&0xffffff==0x21160b
    assert report['original_xyz_preserved']
    assert report['coloring_max_range_m']==30.
    assert report['source_frames'][0]['range_clipped_pixels']==1
    assert report['reprojection_max_range_m'] is None


def test_lidar_reprojection_rejects_heldout_coloring_before_any_render(tmp_path):
    import pytest
    from src import rig_reprojection
    np.savez(tmp_path / "rig.npz", color_train_ids=[0], evaluation_ids=[0])
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(rig_reprojection, 'protocols', lambda root: (dict(frames=[{}, {}]),np.array([0]),{}))
        with pytest.raises(ValueError,match='Scoring-heldout'):
            rig_reprojection.score_stages(tmp_path)


def test_inclusive_windows_filter_before_occlusion_and_handle_empty_views(tmp_path, monkeypatch):
    import src.lidar_coloring as module
    trajectory=tmp_path/'lidar_poses.txt'
    times=np.array([-.5,.5,.5001,1.5,2.5,2.5001])
    # Scans just outside either window must not occlude eligible returns.
    xyz=np.array([[.04,0,2],[3.03,0,3],[0,0,1],
                  [.08,0,4],[5.05,0,5],[0,0,.8]],np.float32)
    monkeypatch.setattr(module,'load_world_scans',lambda *_, **kwargs:(times,{trajectory:[p[None] for p in xyz]}))
    image=np.array([[[11,22,33],[44,55,66]]],np.uint8)
    monkeypatch.setattr(module,'read_image',lambda *_, **kwargs:image)
    meta=dict(source=str(tmp_path),frames=[dict(timestamp=t) for t in [0.,2.,6.]],
              image_size=[2,1],intrinsics=np.eye(3).tolist(),distortion=[0]*5)
    report=build_lidar_colored_clouds(tmp_path,meta,dict(initial=np.repeat(np.eye(4)[None],3,axis=0)),
        [0,1,2],dict(depth_min=.5,depth_max=80.))['initial']
    cloud=read_cloud(tmp_path/'initial.pcd')
    np.testing.assert_array_equal(cloud['xyz'],xyz[[0,1,3,4]])
    np.testing.assert_array_equal(cloud['source'],[0,0,1,1])
    assert report['source_report']['per_image_scan_time_window']==1.
    assert [r['scans'] for r in report['source_frames']]==[2,2,0]
    assert [r['points'] for r in report['source_frames']]==[2,2,0]
    assert report['source_report']['scans_contributing_color']==4


def test_unique_color_uses_nearest_visible_training_camera(tmp_path, monkeypatch):
    import src.lidar_coloring as module
    trajectory=tmp_path/'lidar_poses.txt'
    xyz=np.array([[0.,0.,5.]],np.float32)
    monkeypatch.setattr(module,'load_world_scans',lambda *_, **kwargs:(np.array([0.]),{trajectory:[xyz]}))
    def image(meta, frame):
        assert frame != 1
        return np.array([[[frame,22,33]]],np.uint8)
    monkeypatch.setattr(module,'read_image',image)
    meta=dict(source=str(tmp_path),frames=[dict(timestamp=t) for t in [0.,.1,.5]],
              image_size=[1,1],intrinsics=np.eye(3).tolist(),distortion=[0]*5)
    poses=np.repeat(np.eye(4)[None],3,axis=0)
    poses[:,2,3]=[0.,-4.,-2.]
    report=build_lidar_colored_clouds(tmp_path,meta,dict(final=poses),[2,0],
        dict(depth_min=.5,depth_max=80.))['final']
    cloud=read_cloud(tmp_path/'final.pcd')
    assert report['points']==report['stored_points']==len(cloud)==1
    assert cloud['source'][0]==2 and cloud['rgb'][0]&0xffffff==0x211602
    assert [r['points'] for r in report['source_frames']]==[0,1]


def test_closer_camera_outside_window_cannot_override_boundary_source(tmp_path, monkeypatch):
    import src.lidar_coloring as module
    path = tmp_path/'lidar_poses.txt'
    times = np.array([3., 10.])
    scans = [np.array([[0., 0., z]], np.float32) for z in (1., 6.)]
    monkeypatch.setattr(module, 'load_world_scans', lambda *a, **kw: (times, {path:scans}))
    monkeypatch.setattr(module, 'read_image',
                        lambda meta, frame: np.array([[[frame+1, 0, 0]]], np.uint8))
    meta = dict(source=str(tmp_path), frames=[dict(timestamp=t) for t in [9.499,9.5,10.5]],
                image_size=[1,1], intrinsics=np.eye(3).tolist(), distortion=[0]*5)
    poses = np.repeat(np.eye(4)[None],3,axis=0)
    poses[0,2,3] = -4.
    build_lidar_colored_clouds(tmp_path,meta,dict(lidar=poses),[2,0,1],dict(depth_min=.5,depth_max=80.))
    cloud = read_cloud(tmp_path/'lidar.pcd')
    # The two eligible cameras are equidistant, so the earlier frame wins.
    np.testing.assert_array_equal(cloud['xyz'],scans[1])
    np.testing.assert_array_equal(cloud['source'],[1])
    assert cloud['rgb'][0] & 255 == 2
