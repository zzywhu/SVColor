"""Bounded, deterministic display clouds; never used for evaluation metrics."""
from pathlib import Path
import time

import numpy as np

from src.colored_cloud import header, read_cloud


def display_cloud(source, target, max_points, *, poses=None, policy=None):
    """Stream chunks, retain full counts, and sample across the entire input.

    When migrating an old cache, filter in the SOURCE camera, never the viewer
    camera. The full cached map is preserved; output is only a display sample.
    """
    cloud = read_cloud(Path(source))
    total = len(cloud)
    if total == 0:
        raise ValueError(f'Empty viewer input: {source}')
    stride = max(1, (total + max_points - 1)//max_points) if max_points else 1
    count = stored = 0
    started = time.perf_counter()
    chunk_size = 1000000
    if poses is not None:
        poses = np.asarray(poses)
        centres = -np.einsum('nji,nj->ni', poses[:, :3, :3], poses[:, :3, 3])
    with Path(target).open('xb') as stream:
        stream.write(header(0))
        for start in range(0, total, chunk_size):
            data = cloud[start:start+chunk_size]
            xyz = data['xyz']
            valid = np.isfinite(xyz).all(1)
            if poses is not None:
                ids = data['source']
                if np.any(ids < 0) or np.any(ids >= len(poses)):
                    raise ValueError('Viewer cache has invalid source-frame indices')
                delta = xyz-centres[ids]
                distance2 = np.einsum('ij,ij->i', delta, delta)
                z = np.einsum('ij,ij->i', xyz, poses[ids, 2, :3])+poses[ids, 2, 3]
                valid &= (distance2 <= policy.get('coloring_max_range', 30.)**2)
                valid &= (z > policy['depth_min']) & (z < policy['depth_max'])
            count += int(valid.sum())
            valid &= (np.arange(start, start+len(data)) % stride == 0)
            selected = data[valid]
            selected.tofile(stream)
            stored += len(selected)
            if start == 0 or (start//chunk_size) % 20 == 0 or start+len(data) == total:
                print(f'  {Path(target).stem}: {min(start+len(data),total):,}/{total:,} points checked; '
                      f'{stored:,} display points', flush=True)
        stream.seek(0)
        stream.write(header(stored))
    if not stored:
        raise ValueError(f'No visible display points: {target}')
    return dict(points=count, stored_points=stored, source_points=total,
                display_stride=stride, seconds=time.perf_counter()-started)
