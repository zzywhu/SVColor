"""LiDAR keyframe corrections against the frozen shared SVRaster surface."""
import numpy as np
import torch
from src.corner_scene import ray_intervals
def normal_at(field, leaves, positions):
    vox = ((positions - field.minimum[leaves]) / field.size[leaves]).clamp(0, 1)
    return trilinear_normal(field.density[leaves], vox, field.size[leaves])


def trilinear_normal(corners, vox, size):
    basis = torch.stack((1 - vox, vox), dim=-1)
    gradients = []
    for axis in range(3):
        factors = [basis[:, i] for i in range(3)]
        factors[axis] = basis.new_tensor([-1., 1.]).expand(len(basis), 2)
        x, y, z = factors
        weights = (x[:, :, None, None] * y[:, None, :, None] * z[:, None, None, :]).flatten(1)
        gradients.append((corners * weights).sum(1))
    gradient = torch.stack(gradients, dim=1) / size
    strength = gradient.norm(dim=1)
    return gradient / strength[:, None].clamp_min(1e-8), strength


def median_surface(field, origins, directions, intervals):
    """Invert accumulated opacity at 50% of ray mass; keep concentrated, non-grazing hits.

    The selected bin and surface support are discrete. Within the bin both its
    endpoints and its opacity mass are differentiable with respect to the ray.
    Call with a nonempty set of leaf intersections.
    """
    offsets, _, leaves = intervals
    samples = 4
    weights, trans, distances = field.quadrature(origins, directions, intervals,
                                                 return_distances=True, samples=samples)
    prefix = torch.cat((weights.new_zeros(1).double(), weights.ravel().double().cumsum(0)))
    mass = 1 - trans
    goals = prefix[offsets[:-1] * samples, None] + mass[:, None] * mass.new_tensor([.15, .5, .85])
    with torch.no_grad():
        bins = torch.searchsorted(prefix[1:], goals.flatten()).reshape(-1, 3)
        bins = torch.minimum(bins, (offsets[1:] * samples - 1)[:, None]).clamp_min(0)
    median = bins[:, 1]
    seg = median // samples
    fraction = ((goals[:, 1] - prefix[median]) /
                weights.flatten()[median].clamp_min(1e-8)).float().clamp(0, 1)
    dt = distances[seg, 1] - distances[seg, 0]
    depth = distances.flatten()[median] + (fraction - .5) * dt
    with torch.no_grad():
        low, _, high = distances.flatten()[bins].unbind(1)
        normal, strength = normal_at(field, leaves[seg], origins + depth[:, None] * directions)
        valid = (offsets.diff() > 0) & (mass > .8) & (depth > .5) & (high - low < .16 + .025 * depth)
        valid &= (normal.mul(directions).sum(1).abs() > .25) & (strength > .05)
    return depth, normal, valid


@torch.no_grad()
def ray_surfaces(field, origins, directions):
    """Return concentrated median range and density-gradient normal for each LiDAR beam."""
    intervals = ray_intervals(field, origins, directions)
    if not len(intervals[2]):
        return np.zeros(len(origins)), np.zeros_like(origins), np.zeros(len(origins), bool)
    o, d = [torch.as_tensor(v, dtype=field.density.dtype, device=field.keys.device)
            for v in (origins, directions)]
    return tuple(value.cpu().numpy() for value in median_surface(field, o, d, intervals))
