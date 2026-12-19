"""LiDAR-only training of the native SVRaster corner-density representation."""
from functools import cached_property

import numpy as np
from scipy.spatial import cKDTree
import torch
import torch.nn.functional as F
from svraster_cuda.meta import MAX_NUM_LEVELS, STEP_SZ_SCALE

from src.corner_scene import trace_cuda
from src.lidar_octree import compact_octree
from src.lidar_pose_ba import normal_at
from src.lidar_ray_loss import first_return_nll, segment_optical_depth, trilinear_weights
from src.density_activation import exp_linear_11
from src.lidar_echo_confidence import confidence_mean


def scan_plane_labels(points, scan_ids):
    """Estimate within-scan normals, then verify planes in other training scans."""
    from src.lidar_surface import fit_planes

    normals = np.zeros_like(points)
    valid = np.zeros(len(points), bool)
    # The loader emits consecutive runs per scan. Group once even for unordered input.
    order = None if np.all(scan_ids[:-1] <= scan_ids[1:]) else np.argsort(scan_ids, kind='stable')
    grouped = scan_ids if order is None else scan_ids[order]
    bounds = np.r_[0, np.flatnonzero(grouped[1:] != grouped[:-1]) + 1, len(grouped)]
    for start, end in zip(bounds[:-1], bounds[1:]):
        ids = slice(start, end) if order is None else order[start:end]
        if end - start < 50:
            continue
        cloud = points[ids]
        n, center, good = fit_planes(cKDTree(cloud), cloud, cloud, np.eye(3), np.zeros(3))
        good &= np.abs(((cloud - center) * n).sum(1)) < .03
        normals[ids], valid[ids] = n, good
    anchors = np.flatnonzero(valid)
    within_scan = len(anchors)
    if not len(anchors):
        raise ValueError('No reliable within-scan planes')
    tree = cKDTree(points[anchors])
    for begin in range(0, len(anchors), 4096):
        ids = anchors[begin:begin + 4096]
        distance, nearest = tree.query(points[ids], k=min(32, len(anchors)), workers=4)
        if nearest.ndim == 1:
            nearest, distance = nearest[:, None], distance[:, None]
        other = anchors[nearest]
        agreement = np.abs((normals[ids, None] * normals[other]).sum(2)) > np.cos(np.deg2rad(10))
        residual = np.abs(((points[ids, None] - points[other]) * normals[other]).sum(2)) < .03
        confirmed = ((scan_ids[other] != scan_ids[ids, None]) & (distance < .3) & agreement & residual).any(1)
        valid[ids] = confirmed
    return normals, valid, dict(within_scan_planes=within_scan, reliable_measurements=int(valid.sum()),
        source='20/50-neighbor within-scan PCA, confirmed by another training scan within 30 cm',
        max_std_m=.02, max_plane_residual_m=.03, max_normal_angle_deg=10)


class EpochRaySampler:
    """Shuffle the full measurement pool and visit every return before reuse."""
    def __init__(self, count, seed=3721, device='cuda'):
        if count <= 0:
            raise ValueError('Expected a nonempty measurement pool')
        self.count = count
        self.generator = torch.Generator(device=device).manual_seed(seed)
        self.device = device
        self.order = torch.empty(0, dtype=torch.long, device=device)
        self.offset = 0
        self.visits = 0

    def sample(self, batch):
        if batch <= 0:
            raise ValueError('Expected a positive ray batch')
        pieces = []
        remaining = batch
        while remaining:
            if self.offset == len(self.order):
                self.order = torch.randperm(self.count, generator=self.generator, device=self.device)
                self.offset = 0
            take = min(remaining, len(self.order) - self.offset)
            pieces.append(self.order[self.offset:self.offset + take])
            self.offset += take
            self.visits += take
            remaining -= take
        return torch.cat(pieces)


class VoxelLeafIndex:
    """Locate a point in the final sparse layout without materializing ray traversal data."""

    def __init__(self, model):
        self.model = model
        self.sorted_paths, self.path_order = model.octpath.flatten().sort()

    @torch.no_grad()
    def lookup(self, points):
        from src.utils.octree_utils import xyz_2_octpath

        level = torch.full((len(points), 1), MAX_NUM_LEVELS, dtype=torch.int8, device=points.device)
        codes = xyz_2_octpath(points, level, self.model.scene_center, self.model.scene_extent).flatten()
        slot = (torch.searchsorted(self.sorted_paths, codes, right=True) - 1).clamp_min(0)
        ids = self.path_order[slot]
        end = self.sorted_paths[slot] + (1 << (3 * (MAX_NUM_LEVELS - self.model.octlevel[ids].flatten().long())))
        return torch.where((codes >= self.sorted_paths[slot]) & (codes < end), ids, -1)


class GeometryRayField(VoxelLeafIndex):
    """CUDA traversal with live, differentiable native SVRaster density integrals."""
    def __init__(self, model, far=40., near=.02):
        super().__init__(model)
        self.signature = model.signature
        self.keys = model.vox_key.long()
        self.minimum = model.vox_center.detach() - .5 * model.vox_size
        self.size = model.vox_size.detach()
        self.max_level = int(model.octlevel.max())
        self.root_min = model.scene_min.cpu().numpy().astype(np.float64)
        self.extent = model.scene_extent.item()
        self.near, self.far = near, far
        self.samples = model.n_samp_per_vox

    @cached_property
    def cuda_octree(self):
        tree = compact_octree(self.model.octpath.cpu().numpy().flatten(),
                              self.model.octlevel.cpu().numpy().flatten(), MAX_NUM_LEVELS)
        return torch.from_numpy(tree).cuda(), torch.from_numpy(self.root_min).cuda()

    def integrate(self, origin, direction, measured=None, band=None, *, surface=True, distribution=False,diagnostics=False,empty_space=False,ray_gradients=False,density_tape=None):
        if self.signature != self.model.signature:
            raise RuntimeError('Rebuild the geometry field after subdivision')
        offsets, leaves, start, stop = trace_cuda(self, origin.double(), direction.double())
        rows = torch.arange(len(origin), device=origin.device).repeat_interleave(
            offsets.diff(), output_size=len(leaves))
        leaves = leaves.long()
        if not len(leaves):
            if empty_space and measured is not None and not surface:
                # No leaf can attenuate the ray or support a finite return.
                zeros = origin.new_zeros(len(origin))
                package = dict(nll=first_return_nll(zeros, zeros), hit_supported=zeros.bool())
                if diagnostics:
                    package.update(free_optical_depth=zeros, hit_optical_depth=zeros)
                return package
            raise ValueError('No LiDAR rays intersect the geometry field')
        start, stop = start.clamp_min(self.near), stop.clamp_min(self.near)
        minimum, size = self.minimum[leaves], self.size[leaves]
        o, d = origin[rows], direction[rows]
        if ray_gradients:
            # Traversal determines discrete leaf IDs. Inside that topology, the
            # entry/exit distances move with the ray and must remain differentiable.
            parallel = d.abs() < 1e-10
            divisor = d.masked_fill(parallel, 1.)
            a, b = (minimum-o)/divisor, (minimum+size-o)/divisor
            start = torch.minimum(a,b).masked_fill(parallel,-torch.inf).amax(1).clamp_min(self.near)
            stop = torch.maximum(a,b).masked_fill(parallel,torch.inf).amin(1).clamp_max(self.far)
        density = self.model._geo_grid_pts.flatten()[self.keys[leaves]]

        if density_tape is not None:
            density_tape.append((rows, leaves, density.requires_grad_()))

        def integrate_segment(a, b):
            length = (b - a).clamp_min(0)
            entry = (o + a[:, None] * d - minimum) / size
            exit = (o + b[:, None] * d - minimum) / size
            return segment_optical_depth(density, entry, exit, length, self.samples)

        package = {}
        if measured is not None:
            half_band=band[rows] if torch.is_tensor(band) and band.ndim else band
            split = measured[rows] - half_band
            free = integrate_segment(start, torch.minimum(stop, split))
            hit = integrate_segment(torch.maximum(start, split), torch.minimum(stop, measured[rows] + half_band))
            empty = free.new_zeros(len(origin))
            free_depth = empty.index_add(0, rows, free)
            hit_depth = empty.index_add(0, rows, hit)
            package.update(nll=first_return_nll(free_depth, hit_depth),
                           hit_supported=empty.index_add(0, rows,
                               (torch.minimum(stop, measured[rows] + half_band) - torch.maximum(start, split)).clamp_min(0)) > 1e-6)
            if diagnostics:package.update(free_optical_depth=free_depth,hit_optical_depth=hit_depth)
        if not surface:
            return package
        fractions = (torch.arange(self.samples, device=o.device) + .5) / self.samples
        t = start[:, None] + (stop - start)[:, None] * fractions
        xyz = (o[:, None] + t[..., None] * d[:, None] - minimum[:, None]) / size[:, None]
        raw = (trilinear_weights(xyz) * density[:, None]).sum(-1)
        tau = exp_linear_11(raw) * ((stop - start)[:, None] * STEP_SZ_SCALE / self.samples)
        prefix = torch.cat((tau.new_zeros(1).double(), tau.flatten().double().cumsum(0)))
        base = prefix[offsets[:-1] * self.samples]
        before = prefix[:-1].reshape_as(tau) - base[rows, None]
        weight = torch.exp(-before).to(tau.dtype) * -torch.expm1(-tau)
        mass = -torch.expm1((base - prefix[offsets[1:] * self.samples]).to(tau.dtype))
        accumulated = torch.cat((weight.new_zeros(1).double(), weight.flatten().double().cumsum(0)))
        goal = accumulated[offsets[:-1] * self.samples] + mass.double() * .5
        index = torch.searchsorted(accumulated[1:].detach(), goal.detach())
        index = torch.maximum(index, offsets[:-1] * self.samples)
        index = torch.minimum(index, (offsets[1:] * self.samples - 1).clamp_min(0))
        index = index.clamp(0, len(weight.flatten()) - 1)
        segment = index // self.samples
        fraction = ((goal - accumulated[index]) / weight.flatten()[index].clamp_min(1e-8)).float().clamp(0, 1)
        depth = t.flatten()[index] + (fraction - .5) * (stop - start)[segment] / self.samples
        from types import SimpleNamespace
        local_field = SimpleNamespace(minimum=minimum[segment], size=size[segment], density=density[segment])
        normal, strength = normal_at(local_field, torch.arange(len(origin), device=o.device),
                                     origin + depth[:, None] * direction)
        package.update(depth=depth, normal=normal, mass=mass, strength=strength,
                       intersected=offsets.diff() > 0)
        if distribution:
            package['distribution']=dict(weight=weight.flatten(),distance=t.flatten(),
                interval=((stop-start)/self.samples).repeat_interleave(self.samples),
                offsets=offsets*self.samples,rows=rows.repeat_interleave(self.samples))
        return package


def geometry_loss(package, measured, normals, reliable, band, normal_weight,normal_confidence=None,ray_confidence=None):
    """First return, metric rendered range, and normal at the rendered surface."""
    likelihood = confidence_mean(2 * torch.log1p(package['nll'] / 2),ray_confidence)
    supported = (package['intersected'] & (package['mass'] > .5)).detach()
    zero = likelihood * 0
    scale = max(.03, band)
    if supported.any():
        if ray_confidence is None:depth_loss=F.smooth_l1_loss(package['depth'][supported]/scale,measured[supported]/scale)
        else:depth_loss=confidence_mean(F.smooth_l1_loss(package['depth'][supported]/scale,measured[supported]/scale,reduction='none'),ray_confidence[supported])
    else:depth_loss=zero
    normal_supported = (supported & reliable & (package['strength'] > .05) &
                        ((package['depth'] - measured).abs() < max(.25, 2 * band))).detach()
    if normal_supported.any():
        error=1-(package['normal'][normal_supported]*normals[normal_supported]).sum(1).abs().clamp_max(1)
        if normal_confidence is not None:error=error*normal_confidence[normal_supported]
        normal_loss=confidence_mean(error,ray_confidence[normal_supported] if ray_confidence is not None else None)
    else:normal_loss=zero
    loss = likelihood + .1 * depth_loss + normal_weight * normal_loss
    return loss, dict(return_nll=float(likelihood.detach()), depth_loss=float(depth_loss.detach()),
                      normal_loss=float(normal_loss.detach()), normal_samples=int(normal_supported.sum()),
                      band_coverage=float(package['hit_supported'].float().mean()))


def depth_normal_patch_loss(origin, directions, depth, normal, valid):
    """A four-ray cross derives a surface normal from rendered metric ranges.

    Order is +u, -u, +v, -v. Gradients reach both the rendered ranges and the
    center density-gradient normal; cameras, ray directions, and masks are fixed.
    """
    points = origin[:, None] + depth[..., None] * directions
    du = points[:, 0] - points[:, 1]
    dv = points[:, 2] - points[:, 3]
    cross = torch.cross(du, dv, dim=-1)
    length = cross.norm(dim=-1)
    good = (valid & torch.isfinite(cross).all(-1) & (length > 1e-8)).detach()
    if not good.any():
        return (depth.sum() + normal.sum()) * 0, 0
    derived = cross[good] / length[good, None]
    gradient_normal = F.normalize(normal[good], dim=-1)
    error = 1 - (derived * gradient_normal).sum(-1).abs().clamp_max(1)
    return error.mean(), int(good.sum())


def depth_normal_consistency(field, origin, direction, measured, package, reliable, generator, patches=256):
    """LiDAR-centered depth neighborhoods require no RGB or image-space cameras."""
    mask = (reliable & package['intersected'] & (package['mass'] > .8) &
            (package['strength'] > .05) & ((package['depth'] - measured).abs() < .25)).detach()
    selected = mask.nonzero(as_tuple=True)[0]
    if not len(selected):
        return package['depth'].sum() * 0, dict(consistency_patches=0, depth_normal_loss=0.)
    selected = selected[torch.randperm(len(selected), device=selected.device, generator=generator)[:patches]]
    d, o = direction[selected], origin[selected]
    axis = torch.zeros_like(d)
    axis[:, 2] = 1
    axis[d[:, 2].abs() > .9] = d.new_tensor([0., 1., 0.])
    u = F.normalize(torch.cross(d, axis, dim=-1), dim=-1)
    v = torch.cross(d, u, dim=-1)
    spacing = min(.25, max(.06, 2 * field.extent / (2 ** field.max_level)))
    angle = (spacing / measured[selected]).clamp_max(.1)[:, None]
    neighbor_d = F.normalize(torch.stack((d + angle*u, d - angle*u, d + angle*v, d - angle*v), dim=1), dim=-1)
    neighbors = field.integrate(o[:, None].expand(-1, 4, -1).reshape(-1, 3), neighbor_d.reshape(-1, 3))
    depth = neighbors['depth'].reshape(-1, 4)
    valid = ((neighbors['mass'].reshape(-1, 4) > .8) & neighbors['intersected'].reshape(-1, 4)).all(1)
    continuity = torch.maximum(.1 + .02 * measured[selected], measured.new_full((len(selected),), 3 * spacing))
    valid &= (depth - package['depth'][selected, None]).abs().amax(1) < continuity
    loss, count = depth_normal_patch_loss(o, neighbor_d, depth, package['normal'][selected], valid.detach())
    return loss, dict(consistency_patches=count, depth_normal_loss=float(loss.detach()))
