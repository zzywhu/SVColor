"""LiDAR normal estimates used for held-out sensor-consistency evaluation."""
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

from src.dataloader.reader_easycolor import associate, read_trajectory, read_xyz


def lidar_normals(meta, rays, *, trajectory_override=None):
    source = Path(meta['source'])
    times, poses = read_trajectory(trajectory_override or source / 'lidar_poses.txt')
    ids, _, _ = associate(rays.scan_times, times, meta['preparation']['tolerance'])
    normals, supported = [], []
    points_world = rays.origins + rays.directions * rays.ranges[:, None]
    for scan, pose_index in enumerate(ids):
        body = read_xyz(source / 'all_pcd_body' / rays.scan_names[scan])
        pose = poses[pose_index]
        local = (points_world[rays.ray_scan_ids == scan] - pose[:3, 3]) @ pose[:3, :3]
        if len(body) < 20:
            normals.append(np.zeros_like(local))
            supported.append(np.zeros(len(local), dtype=bool))
            continue
        distance, indices = cKDTree(body).query(local, k=20)
        patches = body[indices]
        centered = patches - patches.mean(1, keepdims=True)
        covariance = centered.transpose(0, 2, 1) @ centered / 20
        values, vectors = np.linalg.eigh(covariance)
        normal = vectors[:, :, 0] @ pose[:3, :3].T
        valid = (distance[:, -1] < .5) & (values[:, 0] < .1 * values[:, 1]) & (values[:, 1] > 1e-6)
        normals.append(normal)
        supported.append(valid)
    return np.concatenate(normals), np.concatenate(supported)
