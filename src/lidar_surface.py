"""Reliable training-only LiDAR surface observations for density supervision."""
from pathlib import Path
from collections import OrderedDict

import numpy as np
from scipy.spatial import cKDTree

from src.dataloader.reader_easycolor import associate, read_trajectory


def fit_planes(tree, points, queries, rotation, translation):
    distance, indices = tree.query(queries, k=50)
    patches = points[indices]
    centered = patches - patches.mean(1, keepdims=True)
    values, vectors = np.linalg.eigh(centered.transpose(0, 2, 1) @ centered / 50)
    small = patches[:, :20]
    small = small - small.mean(1, keepdims=True)
    _, small_vectors = np.linalg.eigh(small.transpose(0, 2, 1) @ small / 20)
    normal = vectors[:, :, 0]
    valid = ((distance[:, -1] < .5) & (distance[:, 0] < .1) &
             (values[:, 0] < .05 * values[:, 1]) & (values[:, 1] > 1e-5) &
             (np.sqrt(np.maximum(0, values[:, 0])) < .02) &
             (np.abs((normal * small_vectors[:, :, 0]).sum(1)) > np.cos(np.deg2rad(10))))
    return normal @ rotation.T, patches.mean(1) @ rotation.T + translation, valid


def training_surface_observations(meta, rays):
    from src.dataloader.reader_easycolor import read_xyz

    root = Path(meta['source'])
    timestamps, poses = read_trajectory(root / 'lidar_poses.txt')
    pose_ids, _, _ = associate(rays.scan_times, timestamps, meta['preparation']['tolerance'])
    cache = OrderedDict()

    def scan(index):
        if index not in cache:
            body = read_xyz(root / 'all_pcd_body' / rays.scan_names[index])
            if len(body) < 50:
                raise ValueError('At least 50 points are required for local LiDAR plane fitting')
            cache[index] = body, cKDTree(body)
        cache.move_to_end(index)
        while len(cache) > 13:
            cache.popitem(last=False)
        return cache[index]

    hits = rays.origins + rays.directions * rays.ranges[:, None]
    normals = np.zeros_like(hits)
    valid = np.zeros(len(hits), bool)
    for index, pose_id in enumerate(pose_ids):
        ids = np.flatnonzero(rays.ray_scan_ids == index)
        world = hits[ids]
        pose = poses[pose_id]
        rotation, translation = pose[:3, :3], pose[:3, 3]
        points, tree = scan(index)
        n, center, good = fit_planes(tree, points, (world - translation) @ rotation, rotation, translation)
        good &= np.abs(((world - center) * n).sum(1)) < .03
        good &= np.abs((n * rays.directions[ids]).sum(1)) > .3
        neighbors = [i for i in range(max(0, index - 6), min(len(pose_ids), index + 7)) if i != index]
        confirmations = np.zeros(len(ids), dtype=np.int32)
        for other in neighbors:
            pose = poses[pose_ids[other]]
            r, t = pose[:3, :3], pose[:3, 3]
            points, tree = scan(other)
            other_n, center, other_good = fit_planes(tree, points, (world - t) @ r, r, t)
            confirmations += (other_good & (np.abs((n * other_n).sum(1)) > np.cos(np.deg2rad(10))) &
                              (np.abs(((world - center) * other_n).sum(1)) < .03))
        good &= confirmations >= 2
        normals[ids], valid[ids] = n, good
    return normals, valid
