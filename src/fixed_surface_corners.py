"""Coarse BA on fixed density-median surfaces with shared trilinear RGB corners."""
import cv2
import numpy as np
import torch


@torch.no_grad()
def trace(geo, origins, endpoints):
    # The conditional termination median is evaluated once, outside BA.
    if len(origins) == 0:
        return np.empty((0, 5), dtype=np.float32)
    device = geo.minimum.device
    result = []
    for i in range(0, len(origins), 8192):
        o = torch.as_tensor(origins[i : i + 8192], dtype=torch.float32, device=device)
        d = torch.as_tensor(endpoints[i : i + 8192], dtype=torch.float32, device=device) - o
        length = d.norm(dim=1)
        d = d / length[:, None].clamp_min(1.0e-8)
        out = geo.integrate(o, d)
        depth = out["depth"]
        xyz = o + d * depth[:, None]
        result.append(
            torch.cat([xyz, (depth - length)[:, None], out["mass"][:, None]], 1).cpu().numpy()
        )
    return np.concatenate(result)


def image_band(images, size, sigma):
    # The same effective image scales as matched_voxel_ba, with all RGB channels.
    shape = tuple(np.maximum(8, np.rint(size / max(1.0, sigma / 1.75)).astype(int)))
    sx, sy = sigma * np.array(shape) / size
    return (
        np.stack(
            [
                cv2.GaussianBlur(
                    cv2.resize(im, shape, interpolation=cv2.INTER_AREA).astype(np.float32),
                    (0, 0),
                    sigmaX=sx,
                    sigmaY=sy,
                )[:, :, ::-1]
                for im in images
            ]
        )
        / 255.0
    )


def surface_normals(xyz):
    """Smallest PCA direction of each fixed surface neighborhood."""
    from scipy.spatial import cKDTree

    near = xyz[cKDTree(xyz).query(xyz, k=12)[1]].astype(np.float64)
    near -= near.mean(1, keepdims=True)
    return np.linalg.eigh(near.transpose(0, 2, 1) @ near)[1][:, :, 0]
