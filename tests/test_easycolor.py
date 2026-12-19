import json

import numpy as np
from PIL import Image
import pytest
import yaml

from src.dataloader.reader_easycolor import associate, calibration_parameters, prepare_easycolor


def capture(tmp_path):
    root=tmp_path/'raw';(root/'all_image').mkdir(parents=True);(root/'all_pcd_body').mkdir()
    camera={'cam_width':17,'cam_height':13,'cam_fx':12.,'cam_fy':11.,'cam_cx':8.,'cam_cy':6.}
    ext={'Rcl':[0,-1,0,1,0,0,0,0,1],'Pcl':[.1,.2,.3],
         'extrinsic_R':[1,0,0,0,1,0,0,0,1],'extrinsic_T':[.4,0,0]}
    calibration=tmp_path/'calibration.yaml';calibration.write_text(yaml.safe_dump({'cam_model':camera,'extrin_calib':ext}))
    np.savetxt(root/'lidar_poses.txt',[[0,0,0,0,0,0,0,1],[1,1,0,0,0,0,0,1]])
    for stamp in (0.,1.,1.5):
        Image.new('RGB',(17,13),(120,60,30)).save(root/'all_image'/f'{stamp:.1f}.png')
    points=np.array([[x,y,z] for x in (0.,.2) for y in (0.,.3) for z in (2.,2.5)],np.float32)
    np.save(root/'all_pcd_body/0.0.npy',points)
    np.save(root/'all_pcd_body/1.0.npy',points)
    return root,calibration,points


def test_prepare_keeps_all_images_and_body_frame_mapping(tmp_path):
    root,calibration,points=capture(tmp_path)
    with pytest.warns(UserWarning,match='endpoint'):
        metadata=prepare_easycolor(root,calibration,tmp_path/'prepared',scan_stride=1,voxel_size=0)
    assert len(metadata['frames'])==3 and metadata['image_size']==[17,13]
    _,_,ci=calibration_parameters(yaml.safe_load(calibration.read_text()))
    body=np.eye(4);body[0,3]=1
    np.testing.assert_allclose(metadata['frames'][1]['w2c'],ci@np.linalg.inv(body))
    np.testing.assert_array_equal(metadata['frames'][2]['w2c'],metadata['frames'][1]['w2c'])
    world=np.load(tmp_path/'prepared/lidar_points.npy')
    np.testing.assert_allclose(world,np.concatenate([points,points+[1,0,0]]))
    assert metadata['frames'][2]['endpoint_held'] and metadata['frames'][2]['time_difference_seconds']==.5


def test_rejects_timestamp_gaps_and_raw_output(tmp_path):
    with pytest.raises(ValueError,match='Timestamp'):
        associate([.4],np.array([0.,1.]),.15,1.1)
    with pytest.raises(ValueError,match='Timestamp'):
        associate([2.2],np.array([0.,1.]),.15,1.1)
    root,calibration,_=capture(tmp_path)
    with pytest.raises(ValueError,match='outside'):
        prepare_easycolor(root,calibration,root/'cache')


def test_dense_lidar_loader_keeps_every_valid_return(tmp_path):
    from src.dataloader.lidar_rays import load_lidar_rays

    root, calibration, points = capture(tmp_path)
    with pytest.warns(UserWarning, match='endpoint'):
        meta = prepare_easycolor(root, calibration, tmp_path/'prepared', scan_stride=1, voxel_size=0)
    rays = load_lidar_rays(meta, None)
    assert len(rays.ranges) == 2 * len(points)
    assert set(np.bincount(rays.ray_scan_ids)) == {len(points)}


def test_geosvr_export_preserves_native_images_intrinsics_and_camera_poses(tmp_path):
    from src.geosvr_input import export
    from src.dataloader.pose_inputs import write_camera_table

    root, calibration, _ = capture(tmp_path)
    frames = []
    for index, timestamp in enumerate((0., 1., 1.5)):
        pose = np.eye(4)
        pose[:3, :3] = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        pose[0, 3] = index
        frames.append(dict(timestamp=timestamp, w2c=pose))
    path = tmp_path/'final.txt'
    write_camera_table(path, frames)
    target = tmp_path/'geosvr_input'
    result = export(root, calibration, path, target)
    document = json.loads((target/'transforms.json').read_text())
    assert result['images'] == 3 and not result['images_resized']
    assert (document['w'], document['h']) == (17, 13)
    assert document['cx'] == 8 and document['cy'] == 6
    np.testing.assert_allclose(17/(2*np.tan(document['camera_angle_x']/2)), 12.)
    np.testing.assert_allclose(13/(2*np.tan(document['camera_angle_y']/2)), 11.)
    for original, encoded in zip(frames, document['frames']):
        c2w = np.array(encoded['transform_matrix'])
        c2w[:3, 1:3] *= -1
        np.testing.assert_allclose(np.linalg.inv(c2w), original['w2c'], atol=1e-10)
        assert (target/encoded['file_path']).is_symlink()


def test_deleted_images_keep_their_original_timestamped_poses(tmp_path):
    from src.dataloader.pose_inputs import camera_table, write_camera_table
    from src.dataloader.reader_easycolor import match_camera_timestamps

    frames = [dict(timestamp=t, w2c=np.eye(4)) for t in (3., 1., 2.)]
    for f in frames:
        f['w2c'][0, 3] = f['timestamp']
    path = tmp_path/'pose_init.txt'
    write_camera_table(path, frames)
    poses = camera_table(path, [dict(timestamp=1.000001), dict(timestamp=3.)])
    np.testing.assert_array_equal(poses[:, 0, 3], [1., 3.])
    with pytest.raises(ValueError, match='no camera pose'):
        camera_table(path, [dict(timestamp=4.)])
    with pytest.raises(ValueError, match='Multiple camera poses'):
        match_camera_timestamps([1.], [1., 1.000001])
    with pytest.raises(ValueError, match='same camera pose'):
        match_camera_timestamps([1., 1.000001], [1.])


def test_optimized_camera_poses_keep_lidar_map_in_its_original_frame(tmp_path):
    root, calibration, points = capture(tmp_path)
    pose_file = root / 'camera_poses.txt'
    np.savetxt(pose_file, [[1.5, 4, 0, 0, 0, 0, 0, 1],
                          [0., 2, 0, 0, 0, 0, 0, 1],
                          [1., 3, 0, 0, 0, 0, 0, 1]])
    output = tmp_path / 'prepared'
    metadata = prepare_easycolor(root, calibration, output, scan_stride=1,
                                 voxel_size=0, camera_poses_file=pose_file)
    _, _, camera_from_body = calibration_parameters(yaml.safe_load(calibration.read_text()))
    final_body_from_world = np.eye(4)
    final_body_from_world[0, 3] = -4
    np.testing.assert_allclose(metadata['frames'][-1]['w2c'],
                               camera_from_body @ final_body_from_world)
    assert not any(frame['endpoint_held'] for frame in metadata['frames'])
    assert metadata['camera_pose_source'] == str(pose_file)
    np.testing.assert_allclose(np.load(output / 'lidar_points.npy'),
                               np.concatenate([points, points + [1, 0, 0]]))

    pose_file.write_text('0 2 0 0 0 0 0 1\n1 3 0 0 0 0 0 1\n')
    with pytest.raises(ValueError, match='Timestamp'):
        prepare_easycolor(root, calibration, tmp_path / 'incomplete',
                          camera_poses_file=pose_file)


def test_raw_capture_supplies_frames_and_lidar_without_preparation(tmp_path):
    from src.dataloader.reader_easycolor import capture_metadata
    from src.dataloader.lidar_rays import load_lidar_rays

    root, calibration, points = capture(tmp_path)
    before = set(tmp_path.rglob("*"))
    meta = capture_metadata(root, calibration)
    assert [f["timestamp"] for f in meta["frames"]] == [0., 1., 1.5]
    assert meta["image_size"] == [17,13]
    rays = load_lidar_rays(meta, 32)
    assert rays.scan_names == ("0.0.npy",)
    np.testing.assert_allclose(
        np.sort(rays.origins + rays.directions*rays.ranges[:,None], axis=0),
        np.sort(points, axis=0), atol=1e-6
    )
    assert set(tmp_path.rglob("*")) == before


def test_geometry_uses_30m_lidar_range_without_camera_culling(tmp_path):
    from src.dataloader.lidar_rays import load_lidar_rays
    from src.pure_geometry_training import geometry_metadata

    root, calibration, _ = capture(tmp_path)
    # LiDAR origin is (0.4, 0, 0). Include points on both sides of the sensor.
    scan = np.array([[.4, 0, z] for z in [.49, .5, 20., -25., 30., 30.01]])
    for file in (root / 'all_pcd_body').glob('*.npy'):
        np.save(file, scan)
    meta = geometry_metadata(root, calibration, None)
    for split in ('train', 'test'):
        rays = load_lidar_rays(meta, None, split=split)
        np.testing.assert_allclose(np.unique(rays.ranges), [.5, 20., 25., 30.])
    meta['preparation']['max_range'] = 20.
    old = geometry_metadata(root, calibration, None, prior=meta)
    np.testing.assert_allclose(load_lidar_rays(old, None).ranges, [.5, 20.])


def test_full_capture_includes_scans_outside_camera_window_and_between_keyframes(tmp_path):
    from src.dataloader.reader_easycolor import capture_metadata
    from src.dataloader.lidar_rays import load_lidar_rays, lidar_diagnostic_split
    from src.lidar_evaluation import lidar_normals

    root, calibration, points = capture(tmp_path)
    for image in (root/'all_image').iterdir():
        image.unlink()
    for t in (3, 4):
        Image.new('RGB', (17, 13)).save(root/'all_image'/f'{t}.png')
    times = np.arange(8)
    np.savetxt(root/'lidar_poses.txt', [[t,t,0,0,0,0,0,1] for t in times])
    for t in times:
        np.save(root/'all_pcd_body'/f'{t:.1f}.npy', np.vstack([points, [40,0,0]]))

    meta = capture_metadata(root, calibration, all_lidar_scans=True)
    rays = load_lidar_rays(meta, None)
    np.testing.assert_array_equal(rays.scan_times, times)
    np.testing.assert_array_equal(np.bincount(rays.ray_scan_ids), np.full(8, len(points)))
    assert lidar_diagnostic_split(meta) == 'train'
    sample = load_lidar_rays(meta, 1, max_scans=2, scan_names=rays.scan_names)
    np.testing.assert_array_equal(sample.scan_times, [0,7])
    _, normal_valid = lidar_normals(meta, sample)
    assert not normal_valid.any()
    with pytest.raises(ValueError, match='no held-out'):
        load_lidar_rays(meta, 1, split='test')

    legacy = capture_metadata(root, calibration)
    assert lidar_diagnostic_split(legacy) == 'test'
    np.testing.assert_array_equal(load_lidar_rays(legacy, 1).scan_times, [2])
    np.testing.assert_array_equal(load_lidar_rays(legacy, 1, split='test').scan_times, [3,4,5])
