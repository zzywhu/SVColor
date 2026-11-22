import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import yaml

from src.dataloader.reader_easycolor import associate, calibration_parameters, prepare_easycolor


def test_training_preview_saves_four_views_with_two_normal_maps(tmp_path):
    from types import SimpleNamespace

    import torch
    from src.shared_svraster_ba import write_training_preview

    height, width = 12, 16
    rgb = torch.zeros(3, height, width)
    depth = torch.stack([torch.full((height, width), d) for d in (1., 0., 2.)])
    cameras_rendered = []

    def depth2normal(median):
        torch.testing.assert_close(median, depth[2])
        return rgb

    def render(camera, *, ss, output_depth, output_normal, output_T):
        assert not torch.is_grad_enabled()
        assert ss == 1 and output_depth and output_normal and output_T
        cameras_rendered.append(camera.index)
        return {'color': rgb, 'depth': depth, 'normal': rgb, 'T': rgb[:1]}

    cameras = [SimpleNamespace(index=i, image=rgb, depth2normal=depth2normal) for i in range(7)]
    model = SimpleNamespace(render=render)
    mid = tmp_path / 'mid'
    write_training_preview(mid, model, cameras, 999)
    assert not mid.exists() and not cameras_rendered

    write_training_preview(mid, model, cameras, 1000)
    assert cameras_rendered == [0, 2, 4, 6]
    assert [p.name for p in mid.iterdir()] == ['001000.jpg']
    with Image.open(mid / '001000.jpg') as preview:
        assert preview.size == (4 * width, 4 * height)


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
    from scripts.prepare_geosvr import export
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


def test_official_training_and_cuda_sources_match_upstream_outside_ba_hooks():
    import re

    root=Path(__file__).resolve().parents[1]
    manifest=json.loads((root/'UPSTREAM.json').read_text())
    for name,digest in manifest['files'].items():
        if name=='train.py' or name.startswith('cuda/') or name.startswith('src/sparse_voxel'):
            source = (root / name).read_bytes()
            if name == 'train.py':
                source = re.sub(
                    rb'^[ ]+# BEGIN SVCOLOR BA HOOK\n.*?^[ ]+# END SVCOLOR BA HOOK\n',
                    b'', source, flags=re.M | re.S,
                )
            if name == 'cuda/src/backward.cu':
                source = re.sub(
                    rb'^[ ]+// BEGIN SVCOLOR GEOSVR HOOK\n.*?^[ ]+// END SVCOLOR GEOSVR HOOK\n\n',
                    b'', source, flags=re.M | re.S,
                )
            if name == 'cuda/binding.cpp':
                source = re.sub(
                    rb'^[ ]+// BEGIN SVCOLOR GEOSVR HOOK\n.*?^[ ]+// END SVCOLOR GEOSVR HOOK\n',
                    b'', source, flags=re.M | re.S,
                )
            assert hashlib.sha256(source).hexdigest() == digest, name


def test_gpu_reader_native_images_fixed_camera_and_half_pixel(tmp_path):
    import torch
    if not torch.cuda.is_available():pytest.skip('CUDA not visible')
    from src.dataloader.data_pack import DataPack
    root,calibration,_=capture(tmp_path)
    with pytest.warns(UserWarning):
        prepare_easycolor(root,calibration,tmp_path/'prepared',scan_stride=1)
    data=DataPack(str(tmp_path/'prepared'),res_downscale=1.,use_test=False)
    cameras=data.get_train_cameras()
    assert len(cameras)==3 and not data.get_test_cameras()
    cam=cameras[0]
    assert cam.image.shape==(3,13,17) and not cam.w2c.requires_grad
    assert cam.cx==8.5 and cam.cy==6.5
    local=torch.tensor([[.2,.1,2.]],device='cuda')
    world=local@cam.c2w[:3,:3].T+cam.c2w[:3,3]
    uv=cam.project(world)
    pixel=(uv+1)/2*torch.tensor([17,13],device='cuda')-.5
    torch.testing.assert_close(pixel,torch.tensor([[9.2,6.55]],device='cuda'),atol=1e-5,rtol=1e-5)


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
