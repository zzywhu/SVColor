"""Camera views of the allocated LiDAR voxels before density optimization."""
import numpy as np
import torch
from numba import njit

from src.image_panels import panel
from src.normal_visualization import DISPLAY_RANGE_M, range_bgr


def preview_frames(count):
    from src.dataloader.pose_inputs import split_frame_indices
    train, _ = split_frame_indices(count, 8)
    return train[np.linspace(0, len(train) - 1, min(4, len(train)), dtype=int)]


@njit(cache=True)
def _first_faces(centers, sizes, pose, fx, fy, cx, cy, height, width, far):
    # Rasterize each camera-facing cube face. A range buffer resolves overlap
    # regardless of leaf size or traversal order, without a dense volume.
    origin = pose[:3, 3]
    rotation = np.ascontiguousarray(pose[:3, :3])
    rays = np.empty((height, width, 3), np.float64)
    for y in range(height):
        for x in range(width):
            dx, dy = (x - cx) / fx, (y - cy) / fy
            norm = np.sqrt(1 + dx*dx + dy*dy)
            for axis in range(3):
                rays[y, x, axis] = (rotation[axis, 0]*dx + rotation[axis, 1]*dy + rotation[axis, 2]) / norm

    ranges = np.zeros((height, width), np.float32)
    normals = np.zeros((height, width, 3), np.uint8)
    edges = np.zeros((height, width), np.float32)
    for index in range(len(centers)):
        center = centers[index] - origin
        half = sizes[index] * .5
        nearest = np.maximum(np.abs(center) - half, 0.)
        if nearest @ nearest > far*far:
            continue
        camera_center = center @ rotation
        inside = np.all(np.abs(center) < half)
        for axis in range(3):
            if not inside and abs(center[axis]) < half:
                continue
            a, b = (axis + 1) % 3, (axis + 2) % 3
            for sign in (-1, 1):
                plane = center[axis] + sign*half
                if not inside and sign*plane >= 0:
                    continue
                umin, umax, vmin, vmax = float(width), -1., float(height), -1.
                zmin, zmax = np.inf, -np.inf
                for sa in (-1, 1):
                    for sb in (-1, 1):
                        z = camera_center[2] + half*(sign*rotation[axis, 2] + sa*rotation[a, 2] + sb*rotation[b, 2])
                        zmin, zmax = min(zmin, z), max(zmax, z)
                        if z > 0:
                            px = camera_center[0] + half*(sign*rotation[axis, 0] + sa*rotation[a, 0] + sb*rotation[b, 0])
                            py = camera_center[1] + half*(sign*rotation[axis, 1] + sa*rotation[a, 1] + sb*rotation[b, 1])
                            u, v = fx*px/z + cx, fy*py/z + cy
                            umin, umax = min(umin, u), max(umax, u)
                            vmin, vmax = min(vmin, v), max(vmax, v)
                if zmax <= 0:
                    continue
                if zmin <= 0:
                    umin, umax, vmin, vmax = 0., width-1., 0., height-1.
                for y in range(int(np.ceil(max(0., vmin))), int(np.floor(min(height-1., vmax))) + 1):
                    for x in range(int(np.ceil(max(0., umin))), int(np.floor(min(width-1., umax))) + 1):
                        ray = rays[y, x]
                        if abs(ray[axis]) < 1e-12:
                            continue
                        t = plane / ray[axis]
                        if t <= 0 or t > far or (ranges[y, x] > 0 and t >= ranges[y, x]):
                            continue
                        margin = half - max(abs(t*ray[a] - center[a]), abs(t*ray[b] - center[b]))
                        if margin < -1e-9:
                            continue
                        ranges[y, x] = t
                        normals[y, x, :] = 128
                        normals[y, x, axis] = 0 if ray[axis] > 0 else 255
                        edges[y, x] = max(0., 1. - margin / max(.009*sizes[index], .7*t/fx))
    return ranges, normals, edges, rays


def initial_voxel_panel(frame, image, centers, sizes, pose, intrinsics):
    height, width = image.shape[:2]
    fx, fy, cx, cy = intrinsics
    ranges, normal, edges, rays = _first_faces(
        np.asarray(centers, dtype=np.float64), np.asarray(sizes, dtype=np.float64).reshape(-1),
        np.ascontiguousarray(pose, dtype=np.float64), fx, fy, cx, cy, height, width, DISPLAY_RANGE_M)
    valid = ranges > 0
    color = range_bgr(torch.from_numpy(ranges), torch.from_numpy(valid))
    shade = 1. - .21 * edges[..., None]
    # Derive the fourth panel from the same opaque first hits as the range panel.
    points = rays * ranges[..., None]
    dx = points[1:-1, 2:] - points[1:-1, :-2]
    dy = points[2:, 1:-1] - points[:-2, 1:-1]
    derived = np.cross(dy, dx)
    norm = np.linalg.norm(derived, axis=-1)
    interior = valid[1:-1, 1:-1] & valid[1:-1, 2:] & valid[1:-1, :-2] & valid[2:, 1:-1] & valid[:-2, 1:-1] & (norm > 0)
    derived_rgb = np.zeros_like(normal)
    derived_rgb[1:-1, 1:-1][interior] = np.rint(127.5 * (1. + derived[interior] / norm[interior, None])).astype(np.uint8)
    return panel(frame, [image, np.rint(color*shade).astype(np.uint8),
                         np.rint(normal[..., ::-1]*shade).astype(np.uint8), derived_rgb[..., ::-1]],
                 ['RGB reference only', 'Voxel first-hit range <=30m', 'Voxel face normal', 'First-hit depth normal'])
