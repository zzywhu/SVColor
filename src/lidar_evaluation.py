"""LiDAR normal estimates used for held-out sensor-consistency evaluation."""
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

from src.dataloader.reader_easycolor import associate, read_trajectory, read_xyz, timestamp_files


def lidar_normals(meta, rays):
    source = Path(meta['source'])
    paths = dict((p.name, p) for _, p in timestamp_files(source / 'all_pcd_body', {'.pcd'}))
    times, poses = read_trajectory(source / 'lidar_poses.txt')
    ids, _, _ = associate(rays.scan_times, times, meta['preparation']['tolerance'])
    normals, supported = [], []
    points_world = rays.origins + rays.directions * rays.ranges[:, None]
    for scan, pose_index in enumerate(ids):
        body = read_xyz(paths[rays.scan_names[scan]])
        pose = poses[pose_index]
        local = (points_world[rays.ray_scan_ids == scan] - pose[:3, 3]) @ pose[:3, :3]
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

