"""Shared SVRaster corner density supervised by native LiDAR ray intervals."""

import numpy as np
import torch
from svraster_cuda.meta import MAX_NUM_LEVELS

from src.lidar_octree import trace_intervals
from src.lidar_ray_loss import first_return_nll, segment_optical_depth


@torch.no_grad()
def initialize_surface_leaves(model, rays, level):
    """Allocate cells touched by measured surfaces and their immediate neighbors."""
    hits = rays.origins + rays.directions * rays.ranges[:, None]
    low = np.minimum(hits.min(0), rays.origins.min(0))
    high = np.maximum(hits.max(0), rays.origins.max(0))
    extent = float(np.max(high - low) + 2.)
    center = (low + high) / 2
    root_min = center.astype(np.float64) - extent / 2
    side = 1 << level
    vox = np.floor((hits - root_min) / (extent / side)).astype(np.int64)
    keys = np.unique((vox[:, 0] * side + vox[:, 1]) * side + vox[:, 2])
    occupied = np.column_stack((keys // side ** 2, keys // side % side, keys % side))
    neighbors = []
    for dx, dy, dz in np.ndindex((3, 3, 3)):
        cell = occupied + np.array([dx - 1, dy - 1, dz - 1])
        cell = cell[((cell >= 0) & (cell < side)).all(axis=1)]
        neighbors.append((cell[:, 0] * side + cell[:, 1]) * side + cell[:, 2])
    keys = np.unique(np.concatenate(neighbors))
    grid = np.column_stack((keys // side ** 2, keys // side % side, keys % side))
    model.ijkl_init(center, extent, torch.from_numpy(grid).cuda(), level, density=-6.)


class LidarRayField:
    """Cache intersections for a fixed topology and integrate current trainable densities."""

    def __init__(self, model, rays, half_band, *, intervals=None):
        self.model = model
        self.signature = model.signature
        self.ray_count = len(rays.ranges)
        if intervals is None:
            intervals = trace_intervals(
                rays, model.octpath.cpu().numpy(), model.octlevel.cpu().numpy(),
                MAX_NUM_LEVELS, model.scene_min.cpu().numpy(), model.scene_extent.item(), half_band,
            )
        band_length = np.zeros(self.ray_count, dtype=np.float32)
        interval_rays = np.repeat(np.arange(self.ray_count), np.diff(intervals.offsets))
        np.add.at(band_length, interval_rays[intervals.in_band],
                  intervals.stop[intervals.in_band] - intervals.start[intervals.in_band])
        self.covered = torch.from_numpy(band_length > 1e-6).cuda()
        self.offsets = torch.from_numpy(intervals.offsets).cuda()
        self.leaves = torch.from_numpy(intervals.leaves).cuda()
        self.start = torch.from_numpy(intervals.start).cuda()
        self.stop = torch.from_numpy(intervals.stop).cuda()
        self.in_band = torch.from_numpy(intervals.in_band).cuda()
        self.origins = torch.from_numpy(rays.origins).cuda()
        self.directions = torch.from_numpy(rays.directions).cuda()
        self.minima = model.vox_center - 0.5 * model.vox_size
        self.sizes = model.vox_size
        self.vox_key = model.vox_key
        hit = ((intervals.start <= rays.ranges[interval_rays]) &
               (intervals.stop >= rays.ranges[interval_rays]))
        hit_leaves = np.full(self.ray_count, -1, dtype=np.int64)
        hit_leaves[interval_rays[hit]] = intervals.leaves[hit]
        self.hit_leaves = torch.from_numpy(hit_leaves).cuda()
        self.hits = torch.from_numpy(np.ascontiguousarray(rays.origins + rays.ranges[:, None] * rays.directions)).cuda()

    def normal_loss(self, rays, normals, valid):
        from src.lidar_pose_ba import normal_at
        from types import SimpleNamespace

        leaves = self.hit_leaves[rays]
        supported = valid[rays] & (leaves >= 0)
        rays, leaves = rays[supported], leaves[supported]
        if not len(rays):
            return self.model._geo_grid_pts[0].sum() * 0
        # Gather only selected corners, preserving gradients into the shared density.
        density = self.model._geo_grid_pts.flatten()[self.vox_key[leaves]]
        field = SimpleNamespace(minimum=self.minima[leaves], size=self.sizes[leaves], density=density)
        local_ids = torch.arange(len(leaves), device=leaves.device)
        predicted, _ = normal_at(field, local_ids, self.hits[rays])
        return (1 - (predicted * normals[rays]).sum(1).abs().clamp_max(1)).mean()

    def optical_depth(self, rays):
        if self.signature != self.model.signature:
            raise RuntimeError('Rebuild ray intervals after a topology change')
        starts = self.offsets[rays]
        counts = self.offsets[rays + 1] - starts
        total = int(counts.sum())
        if not total:
            zeros = self.model._geo_grid_pts.new_zeros(len(rays))
            return zeros, zeros
        batch_row = torch.repeat_interleave(torch.arange(len(rays), device=rays.device), counts,
                                            output_size=total)
        interval_rows = starts - (counts.cumsum(0) - counts)
        segments = torch.arange(total, device=rays.device) + interval_rows[batch_row]
        leaves = self.leaves[segments].long()
        ray_ids = rays[batch_row]
        direction = self.directions[ray_ids]
        origin = self.origins[ray_ids]
        begin, end = self.start[segments], self.stop[segments]
        minimum, size = self.minima[leaves], self.sizes[leaves]
        entry = (origin + begin[:, None] * direction - minimum) / size
        exit = (origin + end[:, None] * direction - minimum) / size
        corners = self.model._geo_grid_pts.flatten()[self.vox_key[leaves]]
        thickness = segment_optical_depth(corners, entry, exit, end - begin,
                                          samples=self.model.n_samp_per_vox)
        slot = batch_row + self.in_band[segments].long() * len(rays)
        optical_depth = thickness.new_zeros(2 * len(rays)).index_add(0, slot, thickness)
        return optical_depth[:len(rays)], optical_depth[len(rays):]

    def loss(self, rays):
        free, hit = self.optical_depth(rays)
        return first_return_nll(free, hit).mean()

    @torch.no_grad()
    def measure(self, batch_size=8192):
        totals = torch.zeros(3, device='cuda')
        for start in range(0, self.ray_count, batch_size):
            i = torch.arange(start, min(start + batch_size, self.ray_count), device='cuda')
            free, hit = self.optical_depth(i)
            totals += torch.stack((first_return_nll(free, hit).sum(),
                                   (torch.exp(-free) * -torch.expm1(-hit)).sum(),
                                   (-torch.expm1(-free)).sum()))
        nll, hit_probability, early_opacity = (totals / self.ray_count).tolist()
        return {'rays': self.ray_count, 'band_coverage': self.covered.float().mean().item(),
                'first_return_nll': nll, 'hit_probability': hit_probability,
                'early_opacity': early_opacity}

def fit_lidar_geometry(meta):
    """Fit the corner density once per run and pass the model directly to pose refinement."""
    from time import perf_counter
    from src.dataloader.lidar_rays import load_lidar_rays
    from src.sparse_voxel_model import SparseVoxelModel

    started = perf_counter()
    steps, batch, seed = 1200, 4096, 3721
    rays = load_lidar_rays(meta, 2048, seed=seed)
    model = SparseVoxelModel(n_samp_per_vox=3)
    initialize_surface_leaves(model, rays, level=9)
    field = LidarRayField(model, rays, half_band=.10)
    covered = field.covered.nonzero(as_tuple=True)[0]
    if not len(covered):
        raise ValueError("No training returns intersect the allocated leaves")
    rng = torch.Generator(device="cuda").manual_seed(seed)
    optimizer = torch.optim.Adam([model._geo_grid_pts], lr=.12)
    for step in range(1, steps + 1):
        ids = torch.randint(len(covered), (batch,), generator=rng, device="cuda")
        loss = field.loss(covered[ids])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 100 == 0:
            if not torch.isfinite(loss):
                raise FloatingPointError("LiDAR density optimization diverged")
            print(f"LiDAR density {step}/{steps}", flush=True)
    model._geo_grid_pts.requires_grad_(False)
    return model, dict(source="lidar_scans", iterations=steps, rays_per_scan=2048,
                       training_scans=len(rays.scan_names), rays=len(rays.ranges), voxels=model.num_voxels,
                       level=9, samples_per_voxel=3, half_band_m=.10, batch=batch, lr=.12,
                       seed=seed, scan_selection=meta['preparation'], seconds=perf_counter()-started)
