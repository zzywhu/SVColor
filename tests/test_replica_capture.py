import json

import cv2
import numpy as np

from src.dataloader.pose_inputs import camera_table
from src.dataloader.reader_easycolor import capture_metadata, read_trajectory, timestamp_files
from src.replica_capture import prepare_replica


def test_replica_all_depth_and_timestamped_poses(tmp_path):
    src = tmp_path/'raw'/'room0'
    results = src/'results'
    results.mkdir(parents=True)
    cam = dict(w=4,h=3,fx=2.,fy=4.,cx=1.,cy=1.,scale=1000.)
    (src.parent/'cam_params.json').write_text(json.dumps({'camera':cam}))
    poses = np.repeat(np.eye(4)[None],10,axis=0)
    poses[:,:3,:3] = [[0,-1,0],[1,0,0],[0,0,1]]
    poses[:,0,3] = np.arange(10)*.1
    # A held-out pose cannot be recovered by interpolating its neighbours.
    poses[[0,8],1,3] = [.3,-.2]
    np.savetxt(src/'traj.txt',poses.reshape(-1,16))
    for i in range(10):
        cv2.imwrite(str(results/f'frame{i:06d}.jpg'),np.zeros((3,4,3),np.uint8))
        depth = np.zeros((3,4),np.uint16)
        depth[2,3] = 2000 + 100*i
        cv2.imwrite(str(results/f'depth{i:06d}.png'),depth)
    out = tmp_path/'prepared'/'room0'
    info = prepare_replica(src,src.parent/'cam_params.json',out,frame_stride=1,pixel_stride=1)
    assert info['heldout_frame_ids'] == [0,8] and info['returns'] == 10
    assert info['scan_frame_ids'] == list(range(10)) and info['heldout_depth_used']
    scans = timestamp_files(out/'all_pcd_body',{'.npy'})
    times,body = read_trajectory(out/'lidar_poses.txt')
    np.testing.assert_allclose(times,[t for t,_ in scans])
    np.testing.assert_allclose(body,poses,atol=1e-8)
    np.testing.assert_allclose(np.load(scans[0][1]),[[2.,.5,2.]])
    np.testing.assert_allclose(np.load(scans[8][1]),[[2.8,.7,2.8]])
    meta = capture_metadata(out,out/'calibration.yaml')
    np.testing.assert_allclose(camera_table(out/'pose/pose_init.txt',meta['frames']),np.linalg.inv(poses),atol=1e-8)
    from src.pose_perturbation import jitter_exposures
    from scripts.train_density_rig import prepare_camera_input
    from src.pure_geometry_training import geometry_metadata
    from src.dataloader.lidar_rays import load_lidar_rays
    original = tmp_path/'original'
    ref = prepare_camera_input(out,out/'calibration.yaml',original,1.)
    np.testing.assert_allclose(camera_table(ref,meta['frames']),np.linalg.inv(poses),atol=1e-8)
    assert not json.loads((original/'pose_initialization.json').read_text())['endpoint_held_indices']
    from src.rig_initialization import interpolate_body_poses
    exposure = np.load(original/'exposure_times.npy')
    np.testing.assert_array_equal(exposure, jitter_exposures(times,times[[0,-1]],10.,3721)[0])
    mount = np.linalg.inv(interpolate_body_poses(times,body,exposure)) @ np.linalg.inv(np.load(original/'poses.npy'))
    np.testing.assert_allclose(mount,np.broadcast_to(mount[0],mount.shape),atol=1e-8)
    np.testing.assert_allclose(np.linalg.norm(mount[0,:3,3]),.10,atol=1e-8)
    prepare_camera_input(out,out/'calibration.yaml',tmp_path/'sync',1.,time_jitter_ms=0)
    np.testing.assert_array_equal(np.load(tmp_path/'sync/exposure_times.npy'), times)
    geometry = geometry_metadata(out,out/'calibration.yaml',ref)
    assert len(load_lidar_rays(geometry,None).scan_names)==10


def test_depth_overlap_checks_both_directions_and_visibility(tmp_path):
    from src.replica_capture import depth_supported_edges
    camera = dict(cam_width=16,cam_height=8,cam_fx=10.,cam_fy=10.,cam_cx=8.,cam_cy=4.)
    v,u = np.mgrid[:8:2,:16:2]
    rays = np.stack(((u-8.)/10.,(v-4.)/10.,np.ones_like(u)),axis=-1).reshape(-1,3)
    files = []
    for i,points in enumerate([rays*2,rays*2,rays*3,rays[:2]*2]):
        path = tmp_path/f'{i}.npy'
        np.save(path,points)
        files.append((i,path))
    edges = [(0,1),(0,2),(0,3)]
    assert depth_supported_edges(files,np.repeat(np.eye(4)[None],4,axis=0),edges,camera,2)==[(0,1)]
