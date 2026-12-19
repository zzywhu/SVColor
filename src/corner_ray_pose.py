"""SH0 ray marching and per-camera pose refinement for fixed SVRaster geometry."""

from functools import cached_property

import numpy as np
import torch
from svraster_cuda.meta import MAX_NUM_LEVELS, STEP_SZ_SCALE

from src.lidar_octree import _node_table, _trace_batch, compact_octree
from src.lidar_ray_loss import trilinear_weights
from src.utils.activation_utils import shzero2rgb
from src.density_activation import exp_linear_11


def camera_rays(poses, pixels, intrinsics):
    """Build unit world-space rays from OpenCV pixel centers and C2W poses."""
    local = np.ones((*pixels.shape[:-1], 3), dtype=np.float64)
    local[..., :2] = ((pixels - intrinsics[:2, 2]) /
                      np.diag(intrinsics)[:2])
    local /= np.linalg.norm(local, axis=-1, keepdims=True)
    direction = local @ poses[:, :3, :3].transpose(0, 2, 1)
    origin = np.broadcast_to(poses[:, None, :3, 3], direction.shape)
    return (np.ascontiguousarray(origin.reshape(-1, 3)),
            np.ascontiguousarray(direction.reshape(-1, 3)))


class SH0RayField:
    """The octree selects leaves. PyTorch differentiates their continuous integrals."""

    def __init__(self, model, near=0.05, far=60.):
        self.model = model
        self.signature = model.signature
        self.near, self.far = near, far
        levels = model.octlevel.cpu().numpy().astype(np.int64).reshape(-1)
        paths = model.octpath.cpu().numpy().astype(np.int64).reshape(-1)
        self.nodes = _node_table(paths, levels, MAX_NUM_LEVELS)
        self.max_level = int(levels.max())
        self.root_min = model.scene_min.cpu().numpy().astype(np.float64)
        self.extent = model.scene_extent.item()
        self.keys = model.vox_key.long()
        self.density = model._geo_grid_pts.detach().flatten()[self.keys]
        self.size = model.vox_size.detach().reshape(-1, 1)
        self.minimum = model.vox_center.detach() - self.size * 0.5
        self.samples = model.n_samp_per_vox
        self.fractions = (torch.arange(self.samples, device=self.keys.device) + 0.5) / self.samples

    @cached_property
    def cuda_octree(self):
        paths = self.model.octpath.flatten().cpu().numpy()
        levels = self.model.octlevel.flatten().cpu().numpy()
        return (
            torch.as_tensor(compact_octree(paths, levels, MAX_NUM_LEVELS), device=self.keys.device),
            torch.as_tensor(self.root_min, device=self.keys.device),
        )

    def trace(self, origin, direction):
        if self.signature != self.model.signature:
            raise RuntimeError("Rebuild the ray field after editing the octree")
        # With a zero LiDAR return band the same traversal yields one segment per leaf.
        offsets, leaves, _, _, _ = _trace_batch(
            self.nodes, origin, direction, np.full(len(origin), self.far),
            0., self.root_min, self.extent, self.max_level,
        )
        rows = np.repeat(np.arange(len(origin), dtype=np.int64), np.diff(offsets))
        device = self.keys.device
        return (torch.as_tensor(offsets, device=device),
                torch.as_tensor(rows, device=device),
                torch.as_tensor(leaves, dtype=torch.long, device=device))

    def quadrature(self, origin, direction, intervals, *, return_distances=False, samples=None, leaf_density=None):
        offsets, rows, leaves = intervals
        o, d = origin[rows], direction[rows]
        lower, size = self.minimum[leaves], self.size[leaves]
        parallel = d.abs() < 1e-10
        divisor = torch.where(parallel, 1., d)
        a, b = (lower - o) / divisor, (lower + size - o) / divisor
        start = torch.minimum(a, b).masked_fill(parallel, -torch.inf).amax(1).clamp_min(self.near)
        stop = torch.maximum(a, b).masked_fill(parallel, torch.inf).amin(1).clamp_max(self.far)
        length = (stop - start).clamp_min(0)
        n = self.samples if samples is None else samples
        fractions = self.fractions if samples is None else (torch.arange(n, device=o.device) + .5) / n
        t = start[:, None] + length[:, None] * fractions
        weight = trilinear_weights((o[:, None] + t[..., None] * d[:, None] -
                                    lower[:, None]) / size[:, None])
        if leaf_density is None:
            leaf_density = self.density[leaves]
        sigma = exp_linear_11((weight * leaf_density[:, None]).sum(-1))
        tau = (STEP_SZ_SCALE / n) * sigma * length[:, None]
        # Double precision prevents inter-ray cancellation in the segmented prefix sum.
        flat = tau.flatten().double()
        prefix = torch.cat([flat.new_zeros(1), flat.cumsum(0)])
        before = (prefix[:-1].reshape_as(tau) -
                  prefix[offsets[rows] * n, None]).to(tau.dtype)
        weights = before.neg().exp() * -torch.expm1(-tau)
        residual_t = (prefix[offsets[:-1] * n] - prefix[offsets[1:] * n]).exp().to(origin.dtype)
        if return_distances:
            return weights, residual_t, t
        return weight, weights, residual_t

    def integrate(self, origin, direction, intervals, sh0, layout):
        _, rows, leaves = intervals
        if not len(leaves):
            return origin * 0 + 0.5, origin[:, 0] * 0
        weight, weights, residual_t = self.quadrature(origin, direction, intervals)
        if layout == "corner":
            coefficients = weight @ sh0[self.keys[leaves]]
            radiance = shzero2rgb(coefficients).clamp_min(0)
            contribution = (weights[..., None] * radiance).sum(1)
        else:
            contribution = weights.sum(1, keepdim=True) * shzero2rgb(sh0[leaves]).clamp_min(0)
        rgb = origin.new_zeros(origin.shape).index_add(0, rows, contribution)
        return rgb + 0.5 * residual_t[:, None], 1 - residual_t

    def render(self, poses, pixels, intrinsics, sh0, layout, jacobian=False):
        o, d = camera_rays(poses, pixels, intrinsics)
        intervals = self.trace(o, d)
        origin, direction = (
            torch.as_tensor(array, dtype=self.density.dtype, device=self.keys.device)
            .requires_grad_(jacobian) for array in (o, d)
        )
        rgb, opacity = self.integrate(origin, direction, intervals, sh0, layout)
        if not jacobian:
            return rgb.reshape(*pixels.shape[:2], 3), opacity.reshape(pixels.shape[:2])
        channels = []
        for i in range(3):
            d_o, d_d = torch.autograd.grad(
                rgb[:, i].sum(), (origin, direction), retain_graph=i < 2, allow_unused=True,
            )
            if d_d is None:
                d_d = torch.zeros_like(direction)
            # For R' = Exp(omega) R, d' changes by omega cross d.
            d_rotation = torch.cross(direction.detach(), d_d, dim=1)
            channels.append(torch.cat((d_o, d_rotation), dim=1))
        shape = (*pixels.shape[:2], 3, 6)
        return (rgb.detach().reshape(*pixels.shape[:2], 3), opacity.detach().reshape(pixels.shape[:2]),
                torch.stack(channels, dim=1).reshape(shape))
