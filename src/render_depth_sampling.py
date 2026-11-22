"""Uniform BA candidates drawn inside valid native camera-Z depth maps."""
import numpy as np
import torch


@torch.no_grad()
def sample_depth_pixels(depths, rng, count, *, border, offsets=((0, 0),), max_depth=30.):
    """Keep the baseline random budget, without spending draws on invalid regions.

    Depth maps already contain the renderer's opacity/concentration checks.
    Empty views get masked placeholders, never an all-image fallback. Sampling
    with replacement matches the baseline's independent random pixel draws.
    """
    n, height, width = depths.shape
    if min(height, width) <= 2 * border or count <= 0:
        raise ValueError('Invalid BA candidate budget or image border')
    pixels = np.full((n, count, 2), border, dtype=np.int64)
    valid = np.zeros((n, count), dtype=bool)
    available = np.zeros(n, dtype=np.int64)
    for i in range(n):
        depth = depths[i]
        mask = torch.isfinite(depth) & (depth > 0) & (depth <= max_depth)
        interior = mask[border:height-border, border:width-border].clone()
        for dx, dy in offsets:
            interior &= mask[border+dy:height-border+dy, border+dx:width-border+dx]
        candidates = torch.nonzero(interior, as_tuple=False)
        available[i] = len(candidates)
        if len(candidates):
            indices = torch.as_tensor(rng.integers(len(candidates), size=count), device=depth.device)
            # nonzero is (row,column); all BA factors use (u,v).
            pixels[i] = candidates[indices].flip(1).cpu().numpy() + border
            valid[i] = True
    return pixels, valid, available
