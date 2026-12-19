"""Resampled training rays with independent within-image audit pixels."""
import numpy as np
import torch
from src.corner_variable_projection import CornerPhoto


def audit_pixels(pixels, ids):
    """Reserve disjoint 8x8 pixel tiles in each native view for RGB scoring."""
    return (pixels[..., 0] // 8 + 3 * (pixels[..., 1] // 8) + ids[:, None]) % 8 == 0


def sampling_grid(size, count):
    """Near-square bins, with a two-pixel margin on each side of the image."""
    w, h = size[0] - 4, size[1] - 4
    if min(w, h, count) <= 0:
        raise ValueError("Need a positive budget and a nonempty image interior")
    nx = min(w, count, max(1, round(np.sqrt(count * w / h))))
    return nx, min(h, count // nx)


def grid_candidates(rng, size, cameras, count):
    """Draw five proposals per bin for a square grid, redistributing any remainder."""
    nx, ny = sampling_grid(size, count)
    cells = np.arange(count * 5) % (nx * ny)
    if len(cells) % (nx * ny):
        cells = (cells + rng.integers(nx * ny, size=(cameras, 1))) % (nx * ny)
    uv = np.empty((cameras, count * 5, 2), dtype=np.int64)
    for axis, (bin_id, bins) in enumerate(((cells % nx, nx), (cells // nx, ny))):
        length = size[axis] - 4
        lo = (bin_id * length + bins - 1) // bins
        hi = ((bin_id + 1) * length + bins - 1) // bins
        uv[..., axis] = rng.integers(lo, hi, size=uv.shape[:2]) + 2
    return uv


def grid_ids(uv, size, grid):
    nx, ny = grid
    return ((uv[..., 1]-2) * ny // (size[1]-4)) * nx + (uv[..., 0]-2) * nx // (size[0]-4)


def balanced_indices(rng, pixels, valid, size, grid, budget, previous=None):
    """Allocate each view's valid pixels in rounds, accounting for the first dense draw."""
    n = len(valid)
    bins = grid[0] * grid[1]
    if previous is not None:
        cuts = np.searchsorted(previous.ids, np.arange(n+1))
    rows, cols = [], []
    for i, mask in enumerate(valid):
        candidates = np.flatnonzero(mask)
        if not len(candidates):
            continue
        uv = pixels[i, candidates]
        before = (previous.pixels[cuts[i]:cuts[i+1]] if previous is not None else uv[:0])
        occupied = np.bincount(grid_ids(before, size, grid), minlength=bins)
        # Retain the first random proposal for each pixel. Prefer unseen locations
        # even when two independently seeded batches share a pixel.
        combined = np.concatenate((before, uv))
        _, first = np.unique(combined[:, 1]*size[0] + combined[:, 0], return_index=True)
        repeated = np.ones(len(combined), dtype=bool)
        repeated[first] = False
        repeated = repeated[len(before):]
        cell = grid_ids(uv, size, grid)
        order = np.lexsort((repeated, cell))
        counts = np.bincount(cell, minlength=bins)
        starts = counts.cumsum() - counts
        rank = np.empty(len(cell), dtype=np.int64)
        rank[order] = np.arange(len(cell)) - starts[cell[order]] + occupied[cell[order]]
        chosen = np.lexsort((rng.random(len(cell)), rank, repeated))[:budget]
        # Interframe constraints alternate neighbours by index. Don't correlate
        # the direction of each match with its grid position or quota rank.
        rng.shuffle(chosen)
        rows.append(np.full(len(chosen), i, dtype=np.int64))
        cols.append(candidates[chosen])
    if not rows:
        raise ValueError("No valid image samples in the spatial grid")
    return np.concatenate(rows), np.concatenate(cols)


def sample(field, meta, train, poses, count, k, images, seed=9208, *, train_budget=None,
           spatial=False, previous=None):
    rng = np.random.default_rng(seed)
    n = len(train)
    w, h = meta["image_size"]
    pixels = (grid_candidates(rng, (w, h), n, count) if spatial else
              rng.integers([2, 2], [w - 2, h - 2], size=(n, count * 5, 2)))
    colors = []
    for i, frame in enumerate(train):
        im = images[i]
        u, v = pixels[i].T
        colors.append(im[v, u, ::-1].copy())
    targets = np.stack(colors)
    helper = CornerPhoto(
        field, k, np.arange(n).repeat(count * 5), pixels.reshape(-1, 2), None, 1.0
    )
    valid = (
        torch.cat([b[-1] for b in helper.batches(poses)]).reshape(n, -1).cpu().numpy()
        < 0.06
    )
    audit_xy = pixels
    if "native_audit_size" in meta:
        from src.camera_image_pyramid import native_centres
        audit_xy = native_centres(pixels, meta["native_audit_size"], (w, h))
    audit = audit_pixels(audit_xy, train)

    def select(mask, budget, balance=False):
        if balance:
            ii, jj = balanced_indices(rng, pixels, mask, (w, h), sampling_grid((w, h), count),
                                      budget, previous)
        else:
            ii, jj = np.where(mask & (mask.cumsum(1) <= budget))
        if not len(ii):
            raise ValueError(
                "No density-supported image samples. Check the input camera poses and LiDAR coverage."
            )
        print(
            "rays",
            len(ii),
            "per camera",
            np.percentile(np.bincount(ii, minlength=n), [0, 50, 100]),
            flush=True,
        )
        colors = (
            torch.tensor(targets[ii, jj], device="cuda", dtype=torch.float32) / 255.0
        )
        return CornerPhoto(
            field,
            k,
            ii,
            pixels[ii, jj],
            colors,
            (0.5 / 0.06) * np.sqrt(64 * n / len(ii)),
        )

    return select(valid & ~audit, train_budget or count, spatial), select(valid & audit, max(32, count // 5))


def extend_samples(first, extra, cameras):
    """Second independently seeded draw. The 1x pixels are an exact per-camera prefix."""
    assert first.field is extra.field and first.ridge == extra.ridge
    ids = np.concatenate((first.ids, extra.ids))
    order = np.argsort(ids, kind='stable')
    pixels = np.concatenate((first.pixels, extra.pixels))[order]
    target = torch.cat((first.target,extra.target))[torch.as_tensor(order,device=first.target.device)]
    scale = (0.5 / 0.06) * np.sqrt(64 * cameras / len(ids))
    return CornerPhoto(first.field, first.k, ids[order], pixels, target, scale, first.ridge)
