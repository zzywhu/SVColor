"""Prepare native Replica RGB-D for the SVColor scan and camera readers."""
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import yaml

from src.dataloader.pose_inputs import split_frame_indices, write_camera_table
from src.dataloader.reader_easycolor import read_xyz


def depth_supported_edges(key_files, poses, edges, camera, stride):
    """Check reciprocal depth overlap of the actual training scans at the input poses."""
    height = (camera['cam_height'] + stride - 1)//stride
    width = (camera['cam_width'] + stride - 1)//stride
    scans = [read_xyz(path) for _, path in key_files]
    views = []

    def project(points):
        z = np.maximum(points[:, 2], .001)
        u = np.rint((camera['cam_fx']*points[:, 0]/z + camera['cam_cx'])/stride).astype(int)
        v = np.rint((camera['cam_fy']*points[:, 1]/z + camera['cam_cy'])/stride).astype(int)
        return u, v

    for points in scans:
        u, v = project(points)
        depth = np.full((height, width), np.inf, dtype=np.float32)
        np.minimum.at(depth, (v, u), points[:, 2])
        views.append(depth)
    inverse = np.linalg.inv(poses)

    def support(i, j):
        transform = inverse[j] @ poses[i]
        points = scans[i] @ transform[:3, :3].T + transform[:3, 3]
        u, v = project(points)
        valid = (points[:, 2] > .1) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
        agree = abs(views[j][v[valid], u[valid]] - points[valid, 2]) < .20
        return agree.sum()/len(points)

    return [(i,j) for i,j in edges if min(support(i,j), support(j,i)) >= .15]


def prepare_replica(source, calibration, target, *, frame_stride=10, pixel_stride=8):
    """Write a run-local capture. Camera and depth-scan axes are OpenCV XYZ."""
    source = Path(source).resolve()
    target = Path(target).resolve()
    if source == target or source in target.parents:
        raise ValueError('Replica output must be outside the source scene')
    if min(frame_stride, pixel_stride) < 1:
        raise ValueError('Replica sampling strides must be positive')
    cam = json.loads(Path(calibration).read_text())['camera']
    w, h = int(cam['w']), int(cam['h'])
    fx, fy, cx, cy, scale = (float(cam[key]) for key in ('fx','fy','cx','cy','scale'))
    if min(w,h,fx,fy,scale) <= 0 or not np.isfinite([fx,fy,cx,cy,scale]).all():
        raise ValueError('Invalid Replica camera calibration')
    c2w = np.loadtxt(source/'traj.txt', ndmin=2)
    if c2w.shape[1] != 16:
        raise ValueError('Expected one row-major 4x4 camera-to-world pose per frame')
    c2w = c2w.reshape(-1,4,4)
    photos = sorted((source/'results').glob('frame*.jpg'), key=lambda p:int(p.stem[5:]))[::frame_stride]
    frame_ids = np.array([int(p.stem[5:]) for p in photos],dtype=int)
    color, held = split_frame_indices(len(photos),8)
    if np.any(np.diff(frame_ids)<=0) or frame_ids.min()<0 or frame_ids.max()>=len(c2w):
        raise ValueError('Missing or duplicate RGB frame pose')
    poses = c2w[frame_ids]
    rotations = poses[:,:3,:3]
    if (not np.isfinite(poses).all() or not np.allclose(poses[:,3],[0,0,0,1])
            or not np.allclose(rotations.transpose(0,2,1)@rotations,np.eye(3),atol=1e-4)
            or not np.allclose(np.linalg.det(rotations),1.,atol=1e-4)):
        raise ValueError('Invalid Replica rigid camera trajectory')
    times = np.round(frame_ids/30.,6)
    target.mkdir(parents=True,exist_ok=False)
    for sub in ('all_image','all_pcd_body','pose'):
        (target/sub).mkdir()
    (target/'.svcolor_source').symlink_to(source)
    identity = np.eye(3).ravel().tolist()
    config = dict(capture_family='replica',cam_model=dict(cam_width=w,cam_height=h,scale=1,
        cam_fx=fx,cam_fy=fy,cam_cx=cx,cam_cy=cy),extrin_calib=dict(Rcl=identity,Pcl=[0]*3,
        extrinsic_R=identity,extrinsic_T=[0]*3))
    (target/'calibration.yaml').write_text(yaml.safe_dump(config))
    write_camera_table(target/'pose/pose_init.txt',[
        dict(timestamp=t,w2c=pose) for t,pose in zip(times,np.linalg.inv(poses))])
    np.savetxt(target/'lidar_poses.txt',np.column_stack((times,poses[:,:3,3],
        Rotation.from_matrix(rotations).as_quat())),fmt='%.10f')
    for t,photo in zip(times,photos):
        with Image.open(photo) as im:
            if im.size!=(w,h):
                raise ValueError(f'RGB size differs from calibration: {photo}')
        (target/'all_image'/f'{t:013.6f}.jpg').symlink_to(photo)
    y,x = np.mgrid[:h:pixel_stride,:w:pixel_stride]
    rays = np.stack(((x-cx)/fx,(y-cy)/fy,np.ones_like(x)),axis=-1).astype(np.float32)
    total = 0
    for i in range(len(photos)):
        depth_path = photos[i].with_name('depth'+photos[i].stem[5:]+'.png')
        depth = cv2.imread(str(depth_path),cv2.IMREAD_UNCHANGED)
        if depth is None or depth.shape!=(h,w) or depth.dtype!=np.uint16:
            raise ValueError(f'Expected calibrated uint16 depth: {depth_path}')
        z = depth[::pixel_stride,::pixel_stride].astype(np.float32)/scale
        valid = (z>0)&(z<=10.)
        xyz = rays[valid]*z[valid,None]
        if not len(xyz):
            raise ValueError(f'Empty depth scan: {depth_path}')
        np.save(target/'all_pcd_body'/f'{times[i]:013.6f}.npy',xyz)
        total += len(xyz)
    report=dict(source=str(source),geometry_source='All sampled depth maps, optical-axis depth in metres',
        pose_source='Replica traj.txt camera-to-world; camera and simulated scanner are colocated',
        calibration=str(Path(calibration).resolve()),timestamp_convention='frame ID / 30 seconds (synthetic clock)',
        frame_stride=frame_stride,pixel_stride=pixel_stride,depth_scale=scale,max_depth_m=10.,
        image_size=[w,h],train_frame_ids=frame_ids[color].tolist(),heldout_frame_ids=frame_ids[held].tolist(),
        scan_frame_ids=frame_ids.tolist(),heldout_scope='RGB coloring only',
        # Keep the original drift knots and timestamp-keyed jitter. Historically
        # the first/last scanner poses came from the coloring subset.
        camera_drift_interval=times[color[[0,-1]]].tolist(),
        returns=total,gt_mesh_used=False,heldout_depth_used=True)
    (target/'replica.json').write_text(json.dumps(report,indent=2)+'\n')
    return report
