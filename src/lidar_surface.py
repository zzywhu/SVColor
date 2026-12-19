"""Reliable training-only LiDAR surface observations for density supervision."""
import numpy as np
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
