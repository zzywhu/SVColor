"""One-second source-camera Z-buffer coloring, one RGB sample per measured return."""
from pathlib import Path

import numpy as np
from numba import njit

from src.colored_cloud import POINT, PointProjector, header, load_world_scans, project_source, read_image

COLORING_PROTOCOL = 'lidar-local-zbuffer-unique-1s-v5'
SCAN_HALF_WINDOW_S = 0.5


def scan_windows(times, frames):
    """Inclusive scan-index intervals [lo, hi) around each exposure."""
    times = np.asarray(times, dtype=np.float64)
    stamps = np.asarray([f['timestamp'] for f in frames], dtype=np.float64)
    if not np.isfinite(times).all() or not np.isfinite(stamps).all() or (np.diff(times) < 0).any():
        raise ValueError('Expected finite timestamps and sorted scans')
    return np.column_stack((np.searchsorted(times, stamps - SCAN_HALF_WINDOW_S, side='left'),
                            np.searchsorted(times, stamps + SCAN_HALF_WINDOW_S, side='right')))


@njit(cache=True)
def _select(xyz, pose, pixels, indices, image, frame, lower, upper, radius2,
            best, source, rgb):
    """Each index identifies a scan and return, independent of rounded XYZ."""
    clipped = visible = new = 0
    for j in range(len(indices)):
        i = indices[j]
        x, y, z = xyz[i]
        depth = pose[2, 0]*x + pose[2, 1]*y + pose[2, 2]*z + pose[2, 3]
        u = pose[0, 0]*x + pose[0, 1]*y + pose[0, 2]*z + pose[0, 3]
        v = pose[1, 0]*x + pose[1, 1]*y + pose[1, 2]*z + pose[1, 3]
        distance2 = u*u + v*v + depth*depth
        if distance2 > radius2:
            clipped += 1
            continue
        if not lower < depth < upper:
            continue
        visible += 1
        if distance2 >= best[i]:
            continue
        new += source[i] < 0
        best[i] = distance2
        source[i] = frame
        b, g, r = image[pixels[j]]
        rgb[i] = (255 << 24) | (r << 16) | (g << 8) | b
    return clipped, visible, new


def _write_cloud(path, xyz, source, rgb, limit, num_frames):
    indices = np.flatnonzero(source >= 0)
    if not len(indices):
        raise ValueError(f'No colored LiDAR points for {path.stem}')
    if limit and len(indices) > limit:
        indices = indices[np.linspace(0, len(indices)-1, limit, dtype=int)]
    with path.open('xb') as stream:
        stream.write(header(len(indices)))
        for start in range(0, len(indices), 1000000):
            subset = indices[start:start+1000000]
            data = np.empty(len(subset), dtype=POINT)
            data['xyz'], data['rgb'], data['source'] = xyz[subset], rgb[subset], source[subset]
            data.tofile(stream)
    return np.bincount(source[indices], minlength=num_frames)


def build_lidar_colored_clouds(directory, meta, poses, train_ids, policy, *,
                               lidar_trajectories=None, max_display_points=0, progress=False):
    """Z-buffer only scans within ±0.5 s, then select the nearest eligible view per return."""
    if np.any(meta['distortion']):
        raise ValueError('LiDAR coloring requires rectified images')
    lower, upper = policy['depth_min'], policy['depth_max']
    max_range = float(policy.get('coloring_max_range', 30.))
    if not (0 < lower < upper and np.isfinite(max_range) and max_range > lower):
        raise ValueError('Invalid LiDAR coloring limits')
    ids = np.sort(np.asarray(train_ids, dtype=int))
    if (not len(ids) or len(np.unique(ids)) != len(ids) or max_display_points < 0
            or ids[0] < 0 or ids[-1] >= len(meta['frames'])):
        raise ValueError('Invalid coloring camera set or display budget')
    default = Path(meta['source'])/'lidar_poses.txt'
    trajectories = {name: Path((lidar_trajectories or {}).get(name, default)) for name in poses}
    times, scans = load_world_scans(meta, trajectories.values(), full_capture=True)
    windows = scan_windows(times, meta['frames'])
    used = np.zeros(len(times), dtype=bool)
    for lo, hi in windows[ids]:
        used[lo:hi] = True
    k = np.asarray(meta['intrinsics'])
    width, height = meta['image_size']
    intrinsic = [k[0, 0], k[1, 1], k[0, 2], k[1, 2]]
    reports = {}
    projector = None
    for trajectory, parts in scans.items():
        xyz = np.concatenate(parts)
        ends = np.cumsum([0] + [len(part) for part in parts])
        # Upload once per trajectory. Small maps and CPU-only viewers use the CPU path.
        device_xyz = None
        if len(xyz) >= 1000000:
            import torch
            if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] > xyz.nbytes + width*height*16 + 268435456:
                if projector is None:
                    projector = PointProjector(width, height)
                device_xyz = torch.as_tensor(xyz, device='cuda')
        for name, table in poses.items():
            if trajectories[name] != trajectory:
                continue
            best = np.full(len(xyz), np.inf)
            source = np.full(len(xyz), -1, dtype=np.int32)
            rgb = np.empty(len(xyz), dtype=np.uint32)
            rows = []
            count = 0
            for order, frame in enumerate(ids):
                pose = np.asarray(table[frame], dtype=np.float64)
                lo, hi = windows[frame]
                begin, end = ends[lo], ends[hi]
                if begin == end:
                    rows.append(dict(frame=int(frame), scans=int(hi-lo), visible_points=0, range_clipped_pixels=0))
                    continue
                if device_xyz is None:
                    pixels, indices = project_source(xyz[begin:end], pose, k, height, width)
                else:
                    buf = projector.project(device_xyz[begin:end], np.r_[pose[:3].ravel(), intrinsic]).view(np.int32)
                    pixels = np.flatnonzero(buf >= 0)
                    indices = buf[pixels]
                # Indices from the local Z-buffer must address the original scan/return.
                indices = indices.astype(np.int64, copy=False) + begin
                image = read_image(meta, int(frame)).reshape(-1, 3)
                clipped, visible, new = _select(xyz, pose, pixels, indices, image, int(frame),
                                                lower, upper, max_range**2, best, source, rgb)
                count += new
                rows.append(dict(frame=int(frame), scans=int(hi-lo), visible_points=visible,
                                 range_clipped_pixels=clipped))
                if progress and (order == 0 or (order+1) % 25 == 0 or order+1 == len(ids)):
                    print(f'LiDAR {name}: camera {order+1}/{len(ids)}; {count:,} unique returns', flush=True)
            stored = _write_cloud(Path(directory)/f'{name}.pcd', xyz, source, rgb, max_display_points, len(meta['frames']))
            counts = np.bincount(source[source >= 0], minlength=len(meta['frames'])) if max_display_points else stored
            for row in rows:
                frame = row['frame']
                row.update(points=int(counts[frame]), stored_points=int(stored[frame]))
            contributing = sum(bool((source[a:b] >= 0).any()) for a, b in zip(ends, ends[1:]))
            reports[name] = dict(points=count, stored_points=int(stored.sum()), source_frames=rows,
                geometry='Exposure ±0.5 s Z-buffer, unique measured returns, nearest visible training camera',
                protocol=COLORING_PROTOCOL, original_xyz_preserved=True, depth_min=lower, depth_max=upper,
                coloring_max_range_m=max_range, reprojection_max_range_m=None,
                display_only=bool(max_display_points), source_report=dict(trajectory=str(trajectory),
                    map_points=len(xyz), scans=len(times), assigned_scans=int(used.sum()),
                    scans_contributing_color=contributing, per_image_scan_time_window=2*SCAN_HALF_WINDOW_S,
                    source_scan_half_window_seconds=SCAN_HALF_WINDOW_S,
                    filter='Per-scan EasyColor SOR'), rgb='Training GT RGB only')
    return reports
