"""World-frame range measurements from EasyColor body-frame LiDAR scans."""

from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np
import yaml

from src.dataloader.reader_easycolor import associate, read_trajectory, read_xyz, timestamp_files


@dataclass
class LidarRays:
    origins: np.ndarray
    directions: np.ndarray
    ranges: np.ndarray
    scan_names: tuple[str, ...]
    max_time_error_s: float
    scan_times: np.ndarray | None = None
    ray_scan_ids: np.ndarray | None = None


def load_lidar_rays(metadata, rays_per_scan, *, split='train', max_scans=None, seed=0):
    """Sample disjoint scan sets using the same split as the held-out depth evaluator.

    The available EasyColor PCD export has one timestamp per scan. The points
    and the LiDAR origin therefore use the same scan-level body pose.
    """
    if (split not in ('train', 'test') or (rays_per_scan is not None and rays_per_scan <= 0) or
            (max_scans is not None and max_scans <= 0)):
        raise ValueError('Expected train/test and a positive ray/scan budget')
    preparation = metadata['preparation']
    if preparation['map_file'] is not None:
        raise ValueError('Disjoint scan sets require a prepared capture with known scan stride')
    source = Path(metadata['source'])
    frames = metadata['frames']
    scans = timestamp_files(source / 'all_pcd_body', {'.pcd', '.ply', '.npy', '.npz'})
    scans = [(t, path) for t, path in scans if frames[0]['timestamp'] - 1 <= t <= frames[-1]['timestamp'] + 1]
    stride = preparation['scan_stride']
    if 'scans_used' in metadata and len(scans[::stride]) != metadata['scans_used']:
        raise ValueError('Raw scan list differs from the prepared capture')
    scans = [(t, path) for i, (t, path) in enumerate(scans) if (i % stride == 0) == (split == 'train')]
    if max_scans is not None and len(scans) > max_scans:
        scans = [scans[i] for i in np.linspace(0, len(scans) - 1, max_scans, dtype=int)]
    if not scans:
        raise ValueError(f'No LiDAR scans in the {split} split')

    trajectory = source / 'lidar_poses.txt'
    calibration = Path(metadata['calibration_source'])
    for path, key in [(trajectory, 'trajectory_sha256'), (calibration, 'calibration_sha256')]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != metadata[key]:
            raise ValueError(f'Inputs changed since data preparation: {path}')
    extrinsics = yaml.safe_load(calibration.read_text())['extrin_calib']
    # Scan XYZ is already in body coordinates. Only the sensor origin needs T_I_L.
    origin_in_body = np.asarray(extrinsics.get('extrinsic_T', [0., 0., 0.]), dtype=float)
    if origin_in_body.shape != (3,) or not np.isfinite(origin_in_body).all():
        raise ValueError('Invalid LiDAR origin in body coordinates')
    timestamps, trajectory_poses = read_trajectory(trajectory)
    pose_indices, time_error, _ = associate([t for t, _ in scans], timestamps, preparation['tolerance'])

    rng = np.random.default_rng(seed)
    origins, directions, ranges, scan_names, scan_times, ray_ids = [], [], [], [], [], []
    for (timestamp, path), i in zip(scans, pose_indices):
        relative = read_xyz(path) - origin_in_body
        metric = np.linalg.norm(relative, axis=1)
        valid = np.flatnonzero((metric >= preparation['min_range']) & (metric <= preparation['max_range']) &
                               (metric > 0))
        if len(valid) == 0:
            continue
        # None preserves every valid return for dense geometry training.
        index = valid if rays_per_scan is None else rng.choice(valid, size=min(rays_per_scan, len(valid)), replace=False)
        rotation, translation = trajectory_poses[i, :3, :3], trajectory_poses[i, :3, 3]
        origin = rotation @ origin_in_body + translation
        origins.append(np.broadcast_to(origin, (len(index), 3)))
        directions.append((relative[index] / metric[index, None]) @ rotation.T)
        ranges.append(metric[index])
        ray_ids.append(np.full(len(index), len(scan_names), dtype=np.int32))
        scan_names.append(path.name)
        scan_times.append(timestamp)
    if not scan_names:
        raise ValueError('Selected scans contain no usable range measurements')
    return LidarRays(
        np.concatenate(origins, dtype=np.float32),
        np.concatenate(directions, dtype=np.float32),
        np.concatenate(ranges, dtype=np.float32),
        tuple(scan_names), float(time_error.max()),
        np.asarray(scan_times), np.concatenate(ray_ids),
    )
