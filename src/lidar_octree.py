"""Traverse sparse SVRaster leaves with metric LiDAR rays."""

from dataclasses import dataclass

import numpy as np
from numba import njit, prange, types
from numba.typed import Dict


@dataclass
class RayIntervals:
    offsets: np.ndarray
    leaves: np.ndarray
    start: np.ndarray
    stop: np.ndarray
    in_band: np.ndarray


@njit(cache=True)
def _node_table(paths, levels, encoded_levels):
    # The leading 1 distinguishes the root and zero-valued Morton prefixes.
    nodes = Dict.empty(types.int64, types.int64)
    nodes[1] = -1
    for index in range(len(paths)):
        level = levels[index]
        key = (1 << (3 * level)) | (paths[index] >> (3 * (encoded_levels - level)))
        if key in nodes:
            raise ValueError('Duplicate or overlapping octree leaves')
        nodes[key] = index
        key >>= 3
        while key != 1:
            if key in nodes:
                if nodes[key] >= 0:
                    raise ValueError('Overlapping octree leaves')
                break
            nodes[key] = -1
            key >>= 3
    return nodes


@njit(cache=True)
def compact_octree(paths, levels, encoded_levels):
    """Store eight signed child indices per internal node for CUDA traversal."""
    children = np.full((max(16, len(paths) // 4), 8), -1, dtype=np.int32)
    used = 1
    for leaf in range(len(paths)):
        node = 0
        for depth in range(1, levels[leaf] + 1):
            octant = (paths[leaf] >> (3 * (encoded_levels - depth))) & 7
            child = children[node, octant]
            if depth == levels[leaf]:
                if child != -1:
                    raise ValueError('Duplicate or overlapping octree leaves')
                children[node, octant] = -leaf - 2
                break
            if child < -1:
                raise ValueError('Overlapping octree leaves')
            if child == -1:
                if used == len(children):
                    grown = np.full((2 * used, 8), -1, dtype=np.int32)
                    grown[:used] = children
                    children = grown
                child = used
                children[node, octant] = child
                used += 1
            node = child
    return children[:used]


@njit(cache=True)
def _trace(nodes, origin, direction, distance, half_band, root_min, extent, max_level,
           offset, record, leaves, starts, stops, bands, near):
    limit = distance + half_band
    start, stop = near, limit
    for axis in range(3):
        lo, hi = root_min[axis], root_min[axis] + extent
        ray_o, ray_d = origin[axis], direction[axis]
        if abs(ray_d) < 1e-12:
            if ray_o < lo or ray_o >= hi:
                return 0
            continue
        a, b = (lo - ray_o) / ray_d, (hi - ray_o) / ray_d
        start = max(start, min(a, b))
        stop = min(stop, max(a, b))
    if start >= stop:
        return 0

    split = max(0., distance - half_band)
    side = 1 << max_level
    scale = extent / side
    count = 0
    while stop - start > 1e-8:
        # Probe just inside the next cell at shared faces, in double precision.
        probe = start + min(1e-7, (stop - start) * 0.25)
        x = min(side - 1, max(0, int((origin[0] + probe * direction[0] - root_min[0]) / scale)))
        y = min(side - 1, max(0, int((origin[1] + probe * direction[1] - root_min[1]) / scale)))
        z = min(side - 1, max(0, int((origin[2] + probe * direction[2] - root_min[2]) / scale)))
        key, index, shift = 1, -1, max_level - 1
        for shift_candidate in range(max_level - 1, -1, -1):
            shift = shift_candidate
            octant = (((x >> shift) & 1) << 2) | (((y >> shift) & 1) << 1) | ((z >> shift) & 1)
            key = key * 8 + octant
            index = nodes.get(key, -2)
            if index != -1:
                break
        size = 1 << shift
        end = stop
        for axis in range(3):
            ray_d = direction[axis]
            if abs(ray_d) < 1e-12:
                continue
            coord = x if axis == 0 else (y if axis == 1 else z)
            edge = (coord >> shift) * size
            if ray_d > 0.:
                edge += size
            distance_to_face = (root_min[axis] + edge * scale - origin[axis]) / ray_d
            end = min(end, distance_to_face)
        if end <= start + 1e-9:
            start = min(stop, start + 1e-7)
            continue
        if index >= 0:
            for inside_band in (False, True):
                a = max(start, split) if inside_band else start
                b = end if inside_band else min(end, split)
                if b <= a:
                    continue
                if record:
                    i = offset + count
                    leaves[i], starts[i], stops[i], bands[i] = index, a, b, inside_band
                count += 1
        start = end
    return count


@njit(cache=True, parallel=True)
def _trace_batch(nodes, origins, directions, ranges, half_band, root_min, extent, max_level,
                 near_ranges=None, half_bands=None):
    count = len(ranges)
    offsets = np.zeros(count + 1, dtype=np.int64)
    leaves = np.empty(0, dtype=np.int32)
    starts = stops = np.empty(0, dtype=np.float32)
    bands = np.empty(0, dtype=np.bool_)
    for i in prange(count):
        near = 0. if near_ranges is None else near_ranges[i]
        width = half_band if half_bands is None else half_bands[i]
        offsets[i + 1] = _trace(nodes, origins[i], directions[i], ranges[i], width, root_min,
                                extent, max_level, 0, False, leaves, starts, stops, bands, near)
    offsets = np.cumsum(offsets)
    total = offsets[-1]
    # Separate local names avoid aliases with the count-only pass.
    ids = np.empty(total, dtype=np.int32)
    entry = np.empty(total, dtype=np.float32)
    exit = np.empty(total, dtype=np.float32)
    band = np.empty(total, dtype=np.bool_)
    for i in prange(count):
        near = 0. if near_ranges is None else near_ranges[i]
        width = half_band if half_bands is None else half_bands[i]
        _trace(nodes, origins[i], directions[i], ranges[i], width, root_min,
               extent, max_level, offsets[i], True, ids, entry, exit, band, near)
    return offsets, ids, entry, exit, band


def trace_intervals(rays, paths, levels, encoded_levels, root_min, extent, half_band):
    """Return CSR ray-leaf intersections, clipped at the first-return band."""
    paths = np.asarray(paths, dtype=np.int64).reshape(-1)
    levels = np.asarray(levels, dtype=np.int64).reshape(-1)
    bands = np.asarray(half_band, dtype=np.float64)
    if bands.ndim > 1 or (bands.ndim == 1 and len(bands) != len(rays.ranges)):
        raise ValueError('Expected a scalar return band or one band per ray')
    if (len(paths) == 0 or len(paths) != len(levels) or
            not 1 <= levels.min() <= levels.max() <= encoded_levels <= 20 or
            not np.isfinite(extent) or extent <= 0 or not np.isfinite(bands).all() or np.any(bands <= 0)):
        raise ValueError('Invalid octree geometry or return band')
    nodes = _node_table(paths, levels, encoded_levels)
    return RayIntervals(*_trace_batch(
        nodes, rays.origins, rays.directions, rays.ranges, float(bands.max()),
        np.asarray(root_min, dtype=np.float64), float(extent), int(levels.max()),
        half_bands=bands if bands.ndim else None,
    ))
