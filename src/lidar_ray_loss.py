"""First-return likelihood for ray integrals through an SVRaster density field."""

import torch

from src.density_activation import exp_linear_11


def trilinear_weights(xyz):
    """Return corner weights in SVRaster's x-major, z-minor order."""
    xyz = xyz.clamp(0, 1)
    xyz = torch.stack((1 - xyz, xyz), dim=-1)
    return (xyz[..., 0, :, None, None] * xyz[..., 1, None, :, None] *
            xyz[..., 2, None, None, :]).flatten(start_dim=-3)


def segment_optical_depth(corner_density, entry, exit, length, samples=3):
    """Integrate over one clipped ray-leaf segment per row.

    Entry and exit are in the corresponding leaf's local [0, 1]^3 frame.
    Length is the actual ray-segment length in metres. Midpoint sampling,
    corner order, density activation and distance scale match SVRaster.
    """
    from svraster_cuda.meta import STEP_SZ_SCALE
    if samples not in (1, 2, 3, 4):
        raise ValueError('Use one to four samples per voxel segment')
    fractions = (torch.arange(samples, device=entry.device, dtype=entry.dtype) + 0.5) / samples
    xyz = entry[:, None, :] + fractions[None, :, None] * (exit - entry)[:, None, :]
    weight = trilinear_weights(xyz)
    raw = (corner_density[:, None, :] * weight).sum(dim=-1)
    return exp_linear_11(raw).mean(dim=-1) * (STEP_SZ_SCALE * length)


def first_return_nll(free_optical_depth, hit_optical_depth):
    """Return the per-ray negative log likelihood of a hit in the measured band.

    Inputs are nonnegative optical thicknesses, integrated over the ray before
    and inside the measured range interval, respectively:
        P(hit in band) = exp(-free) * (1 - exp(-hit)).
    Accumulate optical thickness before taking the log to avoid subtracting two
    small or nearly equal transmittances.
    """
    absorbed = -torch.expm1(-hit_optical_depth)
    return free_optical_depth - torch.log(absorbed.clamp_min(torch.finfo(absorbed.dtype).tiny))
