"""Trainable SVRaster corner appearance with fused CUDA ray integration."""
import ctypes
from functools import lru_cache
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
import torch
from svraster_cuda.meta import STEP_SZ_SCALE

from src.corner_ray_pose import SH0RayField, camera_rays
from src.lidar_octree import _trace_batch


def sh_basis(direction):
    """Real spherical harmonics of degrees one through three, in SVRaster order."""
    x, y, z = direction.unbind(-1)
    return torch.stack(
        (
            -0.4886025119029199 * y,
            0.4886025119029199 * z,
            -0.4886025119029199 * x,
            1.0925484305920792 * x * y,
            -1.0925484305920792 * y * z,
            0.31539156525252005 * (2 * z * z - x * x - y * y),
            -1.0925484305920792 * x * z,
            0.5462742152960396 * (x * x - y * y),
            -0.5900435899266435 * y * (3 * x * x - y * y),
            2.890611442640554 * x * y * z,
            -0.4570457994644658 * y * (4 * z * z - x * x - y * y),
            0.3731763325901154 * z * (2 * z * z - 3 * x * x - 3 * y * y),
            -0.4570457994644658 * x * (4 * z * z - x * x - y * y),
            1.445305721320277 * z * (x * x - y * y),
            -0.5900435899266435 * x * (x * x - 3 * y * y),
        ),
        dim=-1,
    )


@lru_cache(maxsize=1)
def integrator():
    major, minor = torch.cuda.get_device_capability()
    source = Path(__file__).resolve().parents[1] / "cuda/src/corner_integrator.cu"
    with tempfile.TemporaryDirectory() as temp:
        library = Path(temp) / "integrator.so"
        subprocess.run(
            [
                shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc",
                "-O3",
                "--shared",
                "-Xcompiler",
                "-fPIC",
                f"-arch=sm_{major}{minor}",
                str(source),
                "-o",
                str(library),
            ],
            check=True,
        )
        lib = ctypes.CDLL(str(library))
    lib.render_corner_rays.argtypes = (
        [ctypes.c_int]
        + [ctypes.c_void_p] * 14
        + [ctypes.c_int, ctypes.c_int, ctypes.c_float]
        + [ctypes.c_void_p] * 8
    )
    lib.trace_corner_intervals.argtypes = (
        [ctypes.c_int] + [ctypes.c_void_p] * 4
        + [ctypes.c_int, ctypes.c_void_p, ctypes.c_double, ctypes.c_double]
        + [ctypes.c_void_p] * 6
    )
    lib.corner_tile_count.argtypes = [ctypes.c_int] * 2
    lib.project_corner_tiles.argtypes = (
        [ctypes.c_int] * 3 + [ctypes.c_float] * 4 + [ctypes.c_void_p] * 4
        + [ctypes.c_float] * 2 + [ctypes.c_void_p] * 4
    )
    lib.corner_tile_sort_bytes.argtypes = [ctypes.c_int] * 2
    lib.corner_tile_sort_bytes.restype = ctypes.c_size_t
    lib.bin_corner_tiles.argtypes = (
        [ctypes.c_int] * 4 + [ctypes.c_void_p] * 11 + [ctypes.c_size_t, ctypes.c_void_p]
    )
    lib.trace_corner_tiles.argtypes = (
        [ctypes.c_int] * 3 + [ctypes.c_void_p] * 8 + [ctypes.c_double] + [ctypes.c_void_p] * 6
    )
    return lib


def camera_directions(k, width, height, device):
    """Unit camera-space rays in row-major native pixel order."""
    y, x = torch.meshgrid(
        torch.arange(height, device=device, dtype=torch.float64),
        torch.arange(width, device=device, dtype=torch.float64), indexing="ij",
    )
    rays = torch.stack(((x - k[0, 2]) / k[0, 0], (y - k[1, 2]) / k[1, 1],
                        torch.ones_like(x)), dim=-1).reshape(-1, 3)
    return torch.nn.functional.normalize(rays, dim=1)


def _trace_device(trace, args, origin):
    n = len(origin)
    stream = torch.cuda.current_stream(origin.device).cuda_stream
    counts = torch.empty(n, dtype=torch.int64, device=origin.device)
    error = trace(*args, counts.data_ptr(), None, None, None, None, stream)
    if error:
        raise RuntimeError(f"CUDA interval count failed with error {error}")
    offsets = counts.new_zeros(n + 1)
    torch.cumsum(counts, dim=0, out=offsets[1:])
    count = int(offsets[-1])
    leaves = torch.empty(count, dtype=torch.int32, device=origin.device)
    entry = torch.empty(count, dtype=torch.float32, device=origin.device)
    exit = torch.empty_like(entry)
    if count:
        error = trace(*args, None, offsets.data_ptr(), leaves.data_ptr(),
                      entry.data_ptr(), exit.data_ptr(), stream)
        if error:
            raise RuntimeError(f"CUDA interval write failed with error {error}")
    return offsets, leaves, entry, exit


def trace_cuda(field, origin, direction, near=None):
    # The CUDA interface reads packed XYZ triples through raw pointers.
    origin, direction = origin.contiguous(), direction.contiguous()
    if near is not None:
        near = near.contiguous()
    tree, root_min = field.cuda_octree
    return _trace_device(integrator().trace_corner_intervals, (
        len(origin), origin.data_ptr(), direction.data_ptr(), tree.data_ptr(),
        near.data_ptr() if near is not None else None, field.max_level,
        root_min.data_ptr(), field.extent, field.far,
    ), origin)


def ray_intervals(field, origins, directions):
    """Detached CUDA ray traversal for differentiable sparse integration."""
    device = field.keys.device
    origin = torch.as_tensor(origins, dtype=torch.float64, device=device)
    direction = torch.as_tensor(directions, dtype=torch.float64, device=device)
    offsets, leaves, _, _ = trace_cuda(field, origin, direction)
    row = torch.arange(len(origin), device=device).repeat_interleave(offsets.diff(), output_size=len(leaves))
    return offsets, row, leaves.long()


def tile_bins(field, c2w, w2c, k, width, height, min_range):
    lib = integrator()
    tiles = lib.corner_tile_count(width, height)
    if not tiles:
        raise ValueError("Image exceeds the SVRaster tile key capacity; use the octree backend")
    n = field.model.num_voxels
    device = field.keys.device
    stream = torch.cuda.current_stream(device).cuda_stream
    bboxes = torch.empty(n, device=device, dtype=torch.int64)
    quadrants = torch.empty(n, device=device, dtype=torch.int32)
    counts = torch.empty_like(quadrants)
    centers = field.model.vox_center.contiguous()
    lengths = field.size.contiguous()
    fx, fy = k[0, 0], k[1, 1]
    cx, cy = k[:2, 2]
    error = lib.project_corner_tiles(
        n, width, height, fx, fy, cx, cy, w2c.data_ptr(), c2w.data_ptr(),
        centers.data_ptr(), lengths.data_ptr(), min_range, field.far, bboxes.data_ptr(),
        quadrants.data_ptr(), counts.data_ptr(), stream,
    )
    if error:
        raise RuntimeError(f"SVRaster tile projection failed with error {error}")
    scan = counts.cumsum(0, dtype=torch.int32)
    duplicates = int(scan[-1])
    if duplicates < 0:
        raise RuntimeError("SVRaster tile list exceeds 32-bit capacity; use the octree backend")
    ranges = torch.zeros(tiles, device=device, dtype=torch.int64)
    ids = torch.empty(duplicates, device=device, dtype=torch.int32)
    if not duplicates:
        return ranges, ids, bboxes
    keys = torch.empty(duplicates, device=device, dtype=torch.int64)
    sorted_keys = torch.empty_like(keys)
    unsorted_ids = torch.empty_like(ids)
    paths = field.model.octpath.contiguous()
    bytes_needed = lib.corner_tile_sort_bytes(duplicates, tiles)
    workspace = torch.empty(bytes_needed, device=device, dtype=torch.uint8)
    error = lib.bin_corner_tiles(
        n, width, height, duplicates, paths.data_ptr(), bboxes.data_ptr(), quadrants.data_ptr(),
        counts.data_ptr(), scan.data_ptr(), keys.data_ptr(), sorted_keys.data_ptr(),
        unsorted_ids.data_ptr(), ids.data_ptr(), ranges.data_ptr(), workspace.data_ptr(),
        bytes_needed, stream,
    )
    if error:
        raise RuntimeError(f"SVRaster tile binning failed with error {error}")
    return ranges, ids, bboxes


def trace_tiles(field, origin, direction, near, bins, width, first_pixel):
    ranges, ids, bboxes = bins
    return _trace_device(integrator().trace_corner_tiles, (
        len(origin), first_pixel, width, ranges.data_ptr(), ids.data_ptr(), bboxes.data_ptr(),
        field.minimum.data_ptr(), field.size.data_ptr(), origin.data_ptr(), direction.data_ptr(),
        near.data_ptr() if near is not None else None, field.far,
    ), origin)


def trace_cpu(field, origin, direction, near=None):
    return _trace_batch(
        field.nodes, origin, direction, np.full(len(origin), field.far), 0.0,
        field.root_min, field.extent, field.max_level, near,
    )[:4]


class CornerIntegration(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, density, color, high, background, data, degree, samples, segment_stats
    ):
        output = density.new_empty((len(background), 7))
        pointers = [t.data_ptr() for t in data]
        error = integrator().render_corner_rays(
            len(background),
            *pointers[:9],
            density.data_ptr(),
            color.data_ptr(),
            high.data_ptr(),
            pointers[9],
            background.data_ptr(),
            degree,
            samples,
            STEP_SZ_SCALE,
            output.data_ptr(),
            None,
            None,
            None,
            None,
            None,
            segment_stats.data_ptr() if segment_stats is not None else None,
            torch.cuda.current_stream().cuda_stream,
        )
        if error:
            raise RuntimeError(f"Corner integration CUDA error {error}")
        ctx.save_for_backward(density, color, high, background, output, *data)
        ctx.degree, ctx.samples = degree, samples
        return output

    @staticmethod
    def backward(ctx, grad):
        density, color, high, background, output, *data = ctx.saved_tensors
        gd, gc, gh, gb = [
            torch.zeros_like(t) for t in (density, color, high, background)
        ]
        error = integrator().render_corner_rays(
            len(background),
            *[t.data_ptr() for t in data[:9]],
            density.data_ptr(),
            color.data_ptr(),
            high.data_ptr(),
            data[9].data_ptr(),
            background.data_ptr(),
            ctx.degree,
            ctx.samples,
            STEP_SZ_SCALE,
            output.data_ptr(),
            grad.contiguous().data_ptr(),
            gd.data_ptr(),
            gc.data_ptr(),
            gh.data_ptr(),
            gb.data_ptr(),
            None,
            torch.cuda.current_stream().cuda_stream,
        )
        if error:
            raise RuntimeError(f"Corner integration backward CUDA error {error}")
        return gd, gc, gh, gb, None, None, None, None


class CornerScene:
    def __init__(self, model):
        self.model = model
        self.far = None
        device = model._geo_grid_pts.device
        model._corner_sh0 = torch.zeros(
            (model.num_grid_pts, 3), device=device, requires_grad=True
        )
        # Register with the official interpolation and topology inheritance machinery.
        if "_corner_sh0" not in model.grid_pts_param_lst:
            model.grid_pts_param_lst.append("_corner_sh0")
        model._background_sh = torch.zeros((16, 3), device=device, requires_grad=True)
        model._shs = torch.zeros(
            (model.num_voxels, 15, 3), device=device, requires_grad=True
        )
        model.active_sh_degree = 0
        self.rebuild()

    def rebuild(self):
        """Rebuild traversal after topology updates, independent of current density values."""
        self.field = SH0RayField(self.model)

    def parameters(self):
        return [
            self.model._geo_grid_pts,
            self.model._corner_sh0,
            self.model._shs,
            self.model._background_sh,
        ]

    @staticmethod
    def _integrate(field, intervals, origin, direction, basis, background, degree,
                   collect_segment_stats=False):
        offsets, leaves, entry, exit = intervals
        device = origin.device
        data = (
            torch.as_tensor(offsets, device=device),
            torch.as_tensor(leaves, device=device, dtype=torch.int32),
            torch.as_tensor(entry, device=device),
            torch.as_tensor(exit, device=device),
            origin,
            direction,
            field.minimum.contiguous(),
            field.size.contiguous(),
            field.keys.contiguous(),
            basis,
        )
        # The first ten inputs describe ray segments and their directional SH basis.
        segment_stats = (
            origin.new_empty((len(leaves), 2)) if collect_segment_stats else None
        )
        output = CornerIntegration.apply(
            field.model._geo_grid_pts,
            field.model._corner_sh0,
            field.model._shs,
            background,
            data,
            (degree + 1) ** 2 - 1,
            field.samples,
            segment_stats,
        )
        if collect_segment_stats:
            return output, (offsets, leaves, segment_stats)
        return output, (offsets, leaves)

    def render(self, poses, pixels, k, degree=0, *, collect_segment_stats=False,
               separate_rgb_gradients=False):
        o, d = camera_rays(poses, pixels, k)
        return self._render_rays(o, d, trace_cpu, degree, collect_segment_stats, separate_rgb_gradients)

    def camera_tiles(self, c2w, k, width, height):
        device = self.field.keys.device
        pose = torch.as_tensor(c2w, dtype=torch.float32, device=device)
        inverse = torch.as_tensor(np.linalg.inv(c2w), dtype=torch.float32, device=device)
        fields = [(self.field, 0.)]
        if self.far is not None:
            fields.append((self.far.field, self.far.min_range))
        return width, {
            field: tile_bins(field, pose, inverse, k, width, height, near)
            for field, near in fields
        }

    def render_camera(self, c2w, local_rays, degree=0, *, collect_segment_stats=False,
                      separate_rgb_gradients=False, tiles=None, first_pixel=0):
        pose = torch.as_tensor(c2w, dtype=local_rays.dtype, device=local_rays.device)
        o = pose[:3, 3].expand(len(local_rays), 3).contiguous()
        d = local_rays @ pose[:3, :3].T
        trace = trace_cuda
        if tiles is not None:
            width, bins = tiles

            def trace(field, origin, direction, near=None):
                return trace_tiles(field, origin, direction, near, bins[field], width, first_pixel)

        return self._render_rays(o, d, trace, degree, collect_segment_stats, separate_rgb_gradients)

    def _render_rays(self, o, d, trace, degree, collect_segment_stats, separate_rgb_gradients):
        intervals = trace(self.field, o, d)
        device = self.model._geo_grid_pts.device
        origin, direction = [
            torch.as_tensor(a, device=device, dtype=torch.float32) for a in (o, d)
        ]
        basis = sh_basis(direction).contiguous()
        full_basis = torch.cat(
            (torch.full((len(o), 1), 0.28209479177387814, device=device), basis), dim=1
        )
        sky = (0.5 + full_basis @ self.model._background_sh).clamp(0, 1)
        layered = self.far is not None or separate_rgb_gradients
        near, segments = self._integrate(
            self.field, intervals, origin, direction, basis,
            torch.zeros_like(sky) if layered else sky, degree, collect_segment_stats,
        )
        if not layered:
            return near, segments

        background = sky
        if self.far is not None:
            # Every far interval must begin behind the last LiDAR voxel on this ray.
            offsets, _, _, exits = intervals
            has_near = offsets[1:] > offsets[:-1]
            if torch.is_tensor(offsets):
                begin = o.new_full((len(o),), self.far.min_range)
                if len(exits):
                    last_exit = exits[(offsets[1:] - 1).clamp_min(0)]
                    begin = torch.where(has_near, torch.maximum(begin, last_exit), begin)
            else:
                begin = np.full(len(o), self.far.min_range)
                begin[has_near] = np.maximum(begin[has_near], exits[offsets[1:][has_near] - 1])
            far = self.far.field
            far_intervals = trace(far, o, d, begin)
            distant, _ = self._integrate(far, far_intervals, origin, direction, basis, sky, 0)
            background = distant[:, :3]

        foreground = near[:, :3]
        transmittance = 1 - near[:, 5:6]
        if separate_rgb_gradients:
            # Route photometric gradients by LiDAR support. Depth and opacity remain near-only.
            supported = near_foreground(near)[:, None]
            foreground = torch.where(supported, foreground, foreground.detach())
            transmittance = torch.where(supported, transmittance, transmittance.detach())
            background = torch.where(supported, background.detach(), background)
        rgb = foreground + transmittance * background
        return torch.cat((rgb, near[:, 3:]), dim=1), segments


def near_foreground(package):
    return (package[:, 5] > 0.85) & (package[:, 6] > 0)
