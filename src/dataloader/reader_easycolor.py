"""EasyColor input for official SVRaster, with fixed camera poses.

Use EasyColor's per-image optimized T_world_body export when requested.
LiDAR scans and their trajectory supply scene bounds.
"""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
from types import SimpleNamespace
import warnings

import cv2
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import yaml


def timestamp_files(folder, suffixes):
    files = []
    for path in Path(folder).iterdir():
        if path.suffix.lower() not in suffixes:
            continue
        match = re.search(r'\d+(?:\.\d+)?', path.stem)
        if match is None:
            raise ValueError(f'Missing timestamp: {path}')
        files.append((float(match.group()), path.resolve()))
    files.sort(key=lambda row: row[0])
    if not files or np.any(np.diff([row[0] for row in files]) <= 0):
        raise ValueError(f'Expected nonempty, unique timestamps in {folder}')
    return files


def read_trajectory(path):
    rows = np.loadtxt(path, ndmin=2)
    if rows.shape[0] == 0 or rows.shape[1] != 8 or not np.isfinite(rows).all():
        raise ValueError('Expected finite TUM: timestamp tx ty tz qx qy qz qw')
    rows = rows[np.argsort(rows[:, 0])]
    if np.any(np.diff(rows[:, 0]) <= 0):
        raise ValueError('Trajectory timestamps must be unique')
    poses = np.tile(np.eye(4), (len(rows), 1, 1))
    poses[:, :3, :3] = Rotation.from_quat(rows[:, 4:]).as_matrix()
    poses[:, :3, 3] = rows[:, 1:4]
    return rows[:, 0], poses


def associate(query, times, tolerance, endpoint_tolerance=None):
    query = np.asarray(query)
    right = np.searchsorted(times, query).clip(0, len(times)-1)
    left = (right-1).clip(0)
    index = np.where(abs(times[left]-query) < abs(times[right]-query), left, right)
    error = abs(times[index]-query)
    outside = (query < times[0]) | (query > times[-1])
    limit = np.where(outside, tolerance if endpoint_tolerance is None else endpoint_tolerance, tolerance)
    if np.any(error > limit):
        bad = np.flatnonzero(error > limit)[0]
        raise ValueError(f'Timestamp {query[bad]} differs by {error[bad]:.3f}s from trajectory (limit {limit[bad]}s)')
    return index, error, outside


def match_camera_timestamps(image_times, pose_times, *, allow_unposed_images=False):
    """Join timestamped camera observations to sorted poses, preserving image order."""
    times = np.asarray(pose_times, dtype=np.float64)
    query = np.asarray(image_times, dtype=np.float64)
    if not len(times) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Camera pose timestamps must be finite, unique and sorted")
    if not np.isfinite(query).all():
        raise ValueError("Image timestamps must be finite")
    tolerance = 2e-6  # Allow pose-file serialization rounding.
    nearest, errors, _ = associate(query, times, np.inf)
    matched = np.flatnonzero(errors <= tolerance)
    if len(matched) != len(query) and not allow_unposed_images:
        bad = int(np.argmax(errors > tolerance))
        raise ValueError(f"Timestamp {query[bad]:.6f} has no camera pose within 2 us")
    if not len(matched):
        raise ValueError("No matching image and camera pose timestamps")
    ids = nearest[matched]
    for neighbor in (ids - 1, ids + 1):
        exists = (neighbor >= 0) & (neighbor < len(times))
        if np.any(np.abs(times[neighbor[exists]] - query[matched[exists]]) <= tolerance):
            raise ValueError("Multiple camera poses match an image timestamp within 2 us")
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Multiple image timestamps match the same camera pose")
    return matched, ids


def camera_intrinsics(calibration):
    camera = calibration['cam_model']
    k = np.array([[camera['cam_fx'], 0, camera['cam_cx']],
                  [0, camera['cam_fy'], camera['cam_cy']], [0, 0, 1]], dtype=np.float64)
    k[:2] *= camera.get('scale', 1.)
    distortion = np.array([camera.get(f'cam_d{i}', 0.) for i in range(4)])
    if not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0 or not np.isfinite(distortion).all():
        raise ValueError('Invalid camera intrinsics')
    return k, distortion


def calibration_parameters(calibration):
    k, distortion = camera_intrinsics(calibration)
    extrinsic = calibration['extrin_calib']
    def transform(rotation, translation):
        t = np.eye(4)
        r = np.asarray(rotation, dtype=float).reshape(3, 3)
        if not np.isfinite(r).all() or not np.allclose(r.T@r, np.eye(3), atol=1e-3) or np.linalg.det(r) < 0:
            raise ValueError('Invalid extrinsic rotation')
        t[:3, :3] = Rotation.from_matrix(r).as_matrix()
        t[:3, 3] = translation
        if not np.isfinite(t).all():
            raise ValueError('Invalid extrinsic translation')
        return t
    t_cl = transform(extrinsic['Rcl'], extrinsic['Pcl'])
    t_il = transform(extrinsic.get('extrinsic_R', np.eye(3)), extrinsic.get('extrinsic_T', [0, 0, 0]))
    return k, distortion, t_cl@np.linalg.inv(t_il)


def native_image_size(cam):
    scale = cam.get("scale", 1.)
    return tuple(int(np.floor(cam[key] * scale + .5)) for key in ("cam_width", "cam_height"))


def is_fastlivo2(source, calibration):
    return Path(source).parent.name.lower() == "fastlivo2" or calibration.get("capture_family") == "fastlivo2"


def raw_image_dir(source):
    primary = source / "all_image"
    backup = source / "all_image_back"
    return backup if not primary.is_dir() and backup.is_dir() else primary


@lru_cache(maxsize=4)
def rectification_maps(size, intrinsics, distortion):
    # EasyColor DatasetIO uses float K,D and fixed-point maps, preserving the pinhole K.
    k = np.asarray(intrinsics, dtype=np.float32).reshape(3, 3)
    return cv2.initUndistortRectifyMap(k, np.asarray(distortion, dtype=np.float32),
                                       np.eye(3), k, size, cv2.CV_16SC2)


def manifest_image(meta, index):
    frame = meta["frames"][index]
    image = cv2.imread(frame["image"], cv2.IMREAD_COLOR)
    if image is None or list(image.shape[1::-1]) != list(meta["image_size"]):
        raise ValueError(f"Unexpected calibrated image size: {frame['image']}")
    if frame.get("rectify"):
        maps = rectification_maps(tuple(meta["image_size"]),tuple(np.ravel(meta["intrinsics"])),
                                  tuple(meta["source_distortion"]))
        image = cv2.remap(image, *maps, cv2.INTER_LINEAR)
    return image


def capture_metadata(source, calibration_path, *, camera_pose_path=None, all_lidar_scans=False, image_dir=None):
    """Select the image observations and describe their common pinhole domain."""
    source, calibration_path = Path(source).resolve(), Path(calibration_path).resolve()
    calibration = yaml.safe_load(calibration_path.read_text())
    k, distortion = camera_intrinsics(calibration)
    cam = calibration["cam_model"]
    size = native_image_size(cam)
    fast = is_fastlivo2(source, calibration)
    if not fast and np.any(distortion):
        raise ValueError("Track-free refinement requires rectified camera inputs")
    images = timestamp_files(Path(image_dir) if image_dir is not None else raw_image_dir(source), {".jpg", ".jpeg", ".png"})
    # KITTI's all_image already contains rectified pinhole RGB. Keep this exact
    # image domain in geometry, SAM masks and the reprojection evaluator.
    kitti = calibration.get("capture_family") == "kitti" or source.parent.name.lower() == "kitti"
    extra = {"image_domain": "rectified_pinhole"} if kitti else {}
    trusted_rectified = False
    if camera_pose_path is not None:
        table = np.loadtxt(camera_pose_path, ndmin=2)
        if table.shape[1] != 14 or not len(table) or not np.isfinite(table).all():
            raise ValueError(f"Expected an EasyColor camera matrix table: {camera_pose_path}")
        matched, _ = match_camera_timestamps([t for t,_ in images], np.sort(table[:,1]), allow_unposed_images=True)
        images = [images[i] for i in matched]
    if fast:
        from src.easycolor_calibration import CFG, FASTLIVO2_PROFILES
        profile = FASTLIVO2_PROFILES.get(source.name)
        if profile is not None:
            published = yaml.safe_load((CFG / f"easycolor_livo2_{profile}.yaml").read_text())
            trusted_rectified = cam == published["cam_model"]
        pose_file = Path(camera_pose_path) if camera_pose_path is not None else source/"pose/pose_init.txt"
        if camera_pose_path is None and pose_file.is_file():
            table = np.loadtxt(pose_file, ndmin=2)
            if table.shape[1] != 14 or not len(table) or not np.isfinite(table).all():
                raise ValueError(f"Expected an EasyColor camera matrix table: {pose_file}")
            times = np.sort(table[:, 1])
            matched, _ = match_camera_timestamps([t for t,_ in images], times, allow_unposed_images=True)
            images = [images[i] for i in matched]
        extra = dict(image_domain="rectified_pinhole", source_distortion=distortion.tolist())
    if 'image_calibration_sha256' in calibration:
        extra['image_calibration_sha256'] = calibration['image_calibration_sha256']
    frames = []
    for timestamp, path in images:
        rectified = source/"all_image_undist"/path.name
        use_existing = trusted_rectified and rectified.is_file()
        selected = rectified if use_existing else path
        if fast or kitti:
            with Image.open(selected) as im:
                if im.size != size:
                    raise ValueError(f"Image/calibration size mismatch: {selected}: {im.size} != {size}")
        frame = dict(timestamp=timestamp,image=str(selected))
        if fast and not use_existing and np.any(distortion):
            frame["rectify"] = True
        frames.append(frame)
    return {
        "source": str(source),
        "calibration_source": str(calibration_path),
        "calibration_sha256": hashlib.sha256(calibration_path.read_bytes()).hexdigest(),
        "trajectory_sha256": hashlib.sha256((source / "lidar_poses.txt").read_bytes()).hexdigest(),
        "image_size": list(size),
        "intrinsics": k.tolist(),
        "distortion": [0.] * 4 if fast else distortion.tolist(),
        "frames": frames, **extra,
        "preparation": {**({"scan_scope": "full_capture"} if all_lidar_scans else {}),
                        "scan_stride": 1 if all_lidar_scans else 5, "map_file": None, "min_range": .5,
                        "max_range": 20., "tolerance": .15},
    }


def read_xyz(path):
    if path.suffix == '.npy':
        points = np.load(path, allow_pickle=False)
    elif path.suffix == '.npz':
        with np.load(path, allow_pickle=False) as data:
            points = data['points']
    else:
        import open3d as o3d
        points = np.asarray(o3d.io.read_point_cloud(str(path)).points)
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError(f'Invalid point array: {path}')
    return points[:, :3][np.isfinite(points[:, :3]).all(1)]


def voxel_reduce(points, voxel_size):
    if voxel_size <= 0:
        return points
    _, keep = np.unique(np.floor(points/voxel_size).astype(np.int64), axis=0, return_index=True)
    return points[np.sort(keep)]


def prepare_easycolor(source, calibration_path, output, scan_stride=5, voxel_size=.06,
                      max_points=250000, min_range=.5, max_range=20., tolerance=.15,
                      endpoint_tolerance=1.1, map_file=None, camera_poses_file=None):
    source, output, calibration_path = Path(source).resolve(), Path(output).resolve(), Path(calibration_path).resolve()
    if output == source or source in output.parents:
        raise ValueError('Prepared data must be outside the raw capture; input is read-only')
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Prepared data directory is not empty: {output}')
    if scan_stride < 1 or max_points < 8 or voxel_size < 0 or not 0 <= min_range < max_range or tolerance < 0 or endpoint_tolerance < 0:
        raise ValueError('Invalid preparation sampling/range/timestamp parameters')
    calibration = yaml.safe_load(calibration_path.read_text())
    k, distortion, t_ci = calibration_parameters(calibration)
    expected_size = native_image_size(calibration['cam_model'])
    images = timestamp_files(raw_image_dir(source), {'.png', '.jpg', '.jpeg'})
    lidar_trajectory = source / 'lidar_poses.txt'
    if camera_poses_file is None or map_file is None:
        lidar_times, lidar_body = read_trajectory(lidar_trajectory)
    image_times = [timestamp for timestamp, _ in images]
    if camera_poses_file is None:
        pose_source = lidar_trajectory
        pose_kind = 'lidar_trajectory'
        times, body = lidar_times, lidar_body
        ids, errors, held = associate(image_times, times, tolerance, endpoint_tolerance)
    else:
        pose_source = Path(camera_poses_file).resolve()
        pose_kind = 'easycolor_camera_poses'
        times, body = read_trajectory(pose_source)
        matched, ids = match_camera_timestamps(image_times, times, allow_unposed_images=is_fastlivo2(source, calibration))
        images = [images[i] for i in matched]
        errors = np.abs(np.asarray(image_times)[matched] - times[ids])
        held = np.zeros(len(images), dtype=bool)
    frames = []
    for (timestamp, path), index, error, endpoint_held in zip(images, ids, errors, held):
        with Image.open(path) as image:
            size = image.size
        if size != expected_size:
            raise ValueError(f'Calibration/image size mismatch: {path}: {size} != {expected_size}')
        frames.append({'image': str(path), 'timestamp': timestamp, 'trajectory_timestamp': float(times[index]),
                       'time_difference_seconds': float(error), 'endpoint_held': bool(endpoint_held),
                       'w2c': (t_ci@np.linalg.inv(body[index])).tolist()})
    held_frames = [f for f in frames if f['endpoint_held']]
    if held_frames:
        warnings.warn(f'{len(held_frames)} images use trajectory endpoint poses; offsets: '+
                      str([round(f['time_difference_seconds'], 6) for f in held_frames]))
    if map_file is not None:
        points = read_xyz(Path(map_file).resolve())
        scan_count = 0
    else:
        scans = timestamp_files(source/'all_pcd_body', {'.pcd', '.ply', '.npy', '.npz'})
        scans = [(t, p) for t, p in scans if images[0][0]-1 <= t <= images[-1][0]+1][::scan_stride]
        if not scans:
            raise ValueError('No scans overlap the image sequence')
        scan_ids, _, _ = associate([t for t, _ in scans], lidar_times, tolerance)
        points = np.empty((0, 3), np.float32)
        chunks = []
        for number, ((_, path), index) in enumerate(zip(scans, scan_ids)):
            local = read_xyz(path)
            distance = np.linalg.norm(local, axis=1)
            local = local[(distance >= min_range) & (distance <= max_range)]
            # all_pcd_body already contains IMU/body-frame coordinates.
            lidar_pose = lidar_body[index]
            chunks.append((local @ lidar_pose[:3, :3].T + lidar_pose[:3, 3]).astype(np.float32))
            if len(chunks) >= 32 or number == len(scans)-1:
                points = voxel_reduce(np.concatenate([points]+chunks), voxel_size)
                chunks = []
        scan_count = len(scans)
    if len(points) < 8:
        raise ValueError('Too few finite LiDAR points')
    bounds = np.stack((points.min(0), points.max(0))).astype(float)
    # Permit planar maps while providing a nondegenerate bounding region.
    thin = bounds[1]-bounds[0] < max(voxel_size, .001)
    bounds[0, thin] -= max(voxel_size, .001)/2
    bounds[1, thin] += max(voxel_size, .001)/2
    points = voxel_reduce(points, voxel_size)
    if len(points) > max_points:
        points = points[np.sort(np.random.default_rng(0).choice(len(points), max_points, replace=False))]
    metadata = {'format': 'svraster_easycolor_v1', 'source': str(source),
        'calibration_source': str(calibration_path), 'calibration_sha256': hashlib.sha256(calibration_path.read_bytes()).hexdigest(),
        'trajectory_sha256': (hashlib.sha256(lidar_trajectory.read_bytes()).hexdigest()
                             if lidar_trajectory.is_file() else None),
        'camera_pose_source': str(pose_source),
        'camera_pose_source_kind': pose_kind,
        'camera_pose_sha256': hashlib.sha256(pose_source.read_bytes()).hexdigest(),
        'image_size': list(expected_size), 'intrinsics': k.tolist(), 'distortion': distortion.tolist(),
        'camera_convention': 'OpenCV T_camera_world; metre; fixed poses',
        'extrinsic_formula': 'T_C_W = T_C_L @ inverse(T_I_L) @ inverse(T_W_I)',
        'raster_principal_point': '(OpenCV principal point + 0.5) / image dimension',
        'frames': frames, 'bounds': bounds.tolist(), 'point_cloud': 'lidar_points.npy',
        'lidar_usage': 'suggested scene bounding only; no density/SDF/depth initialization or pose loss',
        'scans_used': scan_count, 'map_points': len(points),
        'preparation': {'scan_stride': scan_stride, 'voxel_size': voxel_size, 'max_points': max_points,
            'min_range': min_range, 'max_range': max_range, 'tolerance': tolerance,
            'endpoint_tolerance': endpoint_tolerance, 'map_file': None if map_file is None else str(Path(map_file).resolve())}}
    output.mkdir(parents=True, exist_ok=True)
    np.save(output/'lidar_points.npy', points)
    (output/'easycolor.json').write_text(json.dumps(metadata, indent=2)+'\n')
    return metadata


def read_easycolor_dataset(source_path, use_test, test_every, camera_creator):
    root = Path(source_path)
    metadata = json.loads((root/'easycolor.json').read_text())
    if metadata.get('format') != 'svraster_easycolor_v1':
        raise ValueError('Unsupported EasyColor prepared-data format')
    if camera_creator.res_downscale not in (0, 1) or camera_creator.res_width != 0:
        raise ValueError('EasyColor adapter requires native image resolution')
    k = np.asarray(metadata['intrinsics'])
    distortion = np.asarray(metadata['distortion'])
    w, h = metadata['image_size']
    def load(frame):
        raw = cv2.imread(frame['image'], cv2.IMREAD_COLOR)
        if raw is None or raw.shape[:2] != (h, w):
            raise ValueError(f'Invalid source image: {frame["image"]}')
        if np.any(distortion):
            raw = cv2.undistort(raw, k, distortion, None, k)
        return camera_creator(image=Image.fromarray(cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)),
            w2c=np.asarray(frame['w2c'], dtype=np.float32),
            fovx=2*np.arctan(w/(2*k[0,0])), fovy=2*np.arctan(h/(2*k[1,1])),
            cx_p=(k[0,2]+.5)/w, cy_p=(k[1,2]+.5)/h,
            image_name=Path(frame['image']).name, sparse_pt=None)
    import torch
    torch.inverse(torch.eye(3, device='cuda'))  # upstream's CUDA lazy-init guard
    with ThreadPoolExecutor(max_workers=4) as pool:
        cameras = list(pool.map(load, metadata['frames']))
    if use_test:
        if test_every < 2 or len(cameras) < 2:
            raise ValueError('Invalid holdout split')
        train = [c for i,c in enumerate(cameras) if i%test_every]
        test = cameras[::test_every]
    else:
        train, test = cameras, []
    return {'train_cam_lst': train, 'test_cam_lst': test,
            'suggested_bounding': np.asarray(metadata['bounds'], dtype=np.float32),
            'point_cloud': SimpleNamespace(points=np.load(root/metadata['point_cloud'], allow_pickle=False))}
