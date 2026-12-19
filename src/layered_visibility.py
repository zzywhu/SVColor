"""Recover uncolored measured returns using independent, unoccluded RGB observations."""
import numpy as np
import torch
from numba import njit

from src.colored_cloud import PointProjector, read_image
from src.field_coloring import MIN_TRANSMITTANCE, MULTIVIEW_DEPTH_TOLERANCE_M
from src.geosvr_camera import manifest_camera
from src.return_visibility import build, integrate

# Absolute per-channel tolerance in 8-bit training RGB.
RGB_TOLERANCE = 24


def unblocked(z, median, opacity, spread, trans, *, reject_free_space=False):
    """Reject occlusion on the return ray or a confident foreground pixel."""
    tol = MULTIVIEW_DEPTH_TOLERANCE_M
    reliable = (opacity > .8) & (spread < tol) & (median > 0)
    conflict = (median - z).abs() > tol if reject_free_space else median + tol < z
    return (trans > MIN_TRANSMITTANCE) & ~(reliable & conflict)


@njit(cache=True)
def consensus(indices, frames, rgb, distances, tolerance=RGB_TOLERANCE):
    """Pick the largest consistent neighborhood, breaking ties by distance.

    Inputs are grouped by return. A return occurs at most once per camera.
    Use an actual observation as the center so two disagreeing colors cannot
    create a synthetic inlier by averaging first.
    """
    keep = np.zeros(len(indices), np.bool_)
    colors = np.zeros(len(indices), np.uint32)
    a = 0
    while a < len(indices):
        b = a+1
        while b < len(indices) and indices[b] == indices[a]:
            b += 1
        winner = -1
        best = 1
        for i in range(a, b):
            count = 1
            for j in range(a, b):
                if frames[i] == frames[j]:
                    continue
                diff = 0
                for c in range(3):
                    diff = max(diff, abs(np.int32(rgb[i,c]) - np.int32(rgb[j,c])))
                if diff <= tolerance:
                    count += 1
            if count > best or (count == best and winner >= 0 and distances[i] < distances[winner]):
                winner, best = i, count
        if winner >= 0 and best*2 > b-a:
            keep[winner] = True
            r, g, blue = rgb[winner]
            colors[winner] = (255 << 24) | (r << 16) | (g << 8) | blue
        a = b
    return keep, colors


@torch.no_grad()
def recover_samples(model, meta, poses, train_ids, xyz, missing, reach, *, depth_veto=False, reject_free_space=False):
    """Use every return for occlusion, only unknown Z-buffer winners for RGB."""
    from src.lidar_geometry import GeometryRayField

    if len(set(train_ids)) != len(train_ids) or not len(train_ids):
        raise ValueError('Expected distinct training views')
    stats = dict(in_range=0, blocked=0, unblocked_returns=0, multiview_returns=0, recovered=0)
    empty = np.empty(0, np.int32), np.empty(0, np.int32), np.empty(0, np.uint32), stats
    if len(train_ids) < 2 or not np.any(missing):
        return empty
    w, h = meta['image_size']
    k = np.asarray(meta['intrinsics'])
    intr = [k[0,0], k[1,1], k[0,2], k[1,2]]
    project = PointProjector(w, h)
    xyz = torch.from_numpy(np.ascontiguousarray(xyz, dtype=np.float32)).cuda()
    field = GeometryRayField(model, far=reach+1)
    kernel = build()
    candidates = []
    for order, frame in enumerate(sorted(train_ids)):
        pose = poses[frame]
        matrix = np.r_[pose[:3].ravel(), intr]
        hit = project.project(xyz, matrix).view(np.int32)
        pixels = np.flatnonzero(hit >= 0)
        pixels = pixels[missing[hit[pixels]]]
        if not len(pixels):
            continue
        ids = torch.as_tensor(hit[pixels], device='cuda').long()
        pix = torch.as_tensor(pixels, device='cuda')
        origin = torch.as_tensor(np.linalg.inv(pose)[:3,3], device='cuda', dtype=torch.float64)
        direction = xyz[ids].double() - origin
        distance = direction.norm(dim=1)
        z = (direction @ torch.as_tensor(pose[2,:3], device='cuda', dtype=torch.float64)).float()
        valid = (distance <= reach) & (z > .5)
        ids, pix, z, distance = ids[valid], pix[valid], z[valid], distance[valid]
        if not len(ids):
            continue
        stats['in_range'] += len(ids)
        direction = (direction[valid] / distance[:,None]).contiguous()
        r = distance.float()
        band = (MULTIVIEW_DEPTH_TOLERANCE_M * r / z).clamp(.06, .24)
        trans = torch.cat([integrate(kernel, field, origin.expand_as(d).contiguous(), d, rr, bb)[:,0]
                           for d, rr, bb in zip(direction.split(65536), r.split(65536), band.split(65536))])
        ok = trans > MIN_TRANSMITTANCE
        if depth_veto:
            rendered = model.render(manifest_camera(meta, pose), ss=1., output_depth=True, output_T=True)
            alpha = 1 - rendered['T'][0].flatten()[pix]
            med = rendered['depth'][2].flatten()[pix]
            spread = (rendered['depth'][0].flatten()[pix] / alpha.clamp_min(1e-6) - med).abs()
            ok = unblocked(z, med, alpha, spread, trans, reject_free_space=reject_free_space)
        idx = ids[ok].int().cpu().numpy()
        stats['blocked'] += len(ids)-len(idx)
        if len(idx):
            rgb = read_image(meta, int(frame)).reshape(-1,3)[pix[ok].cpu().numpy(),::-1]
            candidates.append((idx, np.full(len(idx), frame, np.int32), rgb, r[ok].cpu().numpy()))
        if order % 50 == 0:
            print('Training view', order+1, '/', len(train_ids), stats, flush=True)
    if not candidates:
        return empty
    idx, frames, rgb, distances = (np.concatenate(x) for x in zip(*candidates))
    order = np.argsort(idx, kind='stable')
    idx, frames, rgb, distances = (a[order] for a in (idx, frames, rgb, distances))
    _, counts = np.unique(idx, return_counts=True)
    stats.update(unblocked_returns=len(counts), multiview_returns=int((counts>=2).sum()))
    keep, colors = consensus(idx, frames, rgb, distances)
    stats['recovered'] = int(keep.sum())
    return idx[keep], frames[keep], colors[keep], stats


def recover(model, meta, poses, train_ids, colored, unknown, reach=30., *, depth_veto=True, reject_free_space=False):
    """Apply the same recovery to an existing training-RGB cloud and its unknown partition."""
    if np.any(unknown['source'] != -2) or not np.isin(colored['source'], train_ids).all():
        raise ValueError('Expected a training-RGB-only baseline and uncolored returns')
    xyz = np.concatenate([colored['xyz'], unknown['xyz']])
    missing = np.zeros(len(xyz), dtype=bool)
    missing[len(colored):] = True
    ids, frames, rgb, stats = recover_samples(
        model, meta, poses, train_ids, xyz, missing, reach,
        depth_veto=depth_veto, reject_free_space=reject_free_space,
    )
    extra = unknown[ids - len(colored)].copy()
    extra['source'], extra['rgb'] = frames, rgb
    return extra, stats
