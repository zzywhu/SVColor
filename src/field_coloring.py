"""Use the trained voxel surface to color unique measured LiDAR returns."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np
import torch

from src.colored_cloud import POINT, header, load_world_scans
from src.corner_schedule import FIELD_COLORING_PROTOCOL as COLORING_PROTOCOL
RANGE_SIGMA_M = 0.045
from src.return_visibility import build, integrate

# Axial half-width for the integration band when there is no local leaf size.
MULTIVIEW_DEPTH_TOLERANCE_M = 0.10
MIN_TRANSMITTANCE = 0.45
MIN_TERMINATION_MASS = 0.18
SURFACE_WIDTH_M = 0.20


def write_points(path, xyz, rgb, sources, keep):
    count = int(keep.sum())
    with path.open("wb") as stream:
        stream.write(header(count))
        for start in range(0, len(xyz), 250000):
            sl = slice(start, start + 250000)
            mask = keep[sl]
            data = np.empty(mask.sum(), dtype=POINT)
            data["xyz"] = xyz[sl][mask]
            r, g, b = np.rint(rgb[sl][mask]).clip(0, 255).astype(np.uint32).T
            data["rgb"] = (255 << 24) | (r << 16) | (g << 8) | b
            data["source"] = sources[sl][mask]
            data.tofile(stream)


def ray_weight(distance, match, visibility):
    """No rendered depth, image-space surface or edge gate."""
    trans, mass = visibility.unbind(1)
    return (
        match
        / distance.clamp_min(1).square()
        * mass
        * ((mass > MIN_TERMINATION_MASS) & (trans > MIN_TRANSMITTANCE))
    )


def fuse_texture(low_sum, high_sum, absolute_sum, total):
    """Retain high frequencies in proportion to signed agreement across source views."""
    w = total[:, None].clamp_min(1.0e-12)
    high = high_sum / w
    agreement = (
        high.abs().mean(1, keepdim=True) / (absolute_sum[:, None] / w + 1.0e-5)
    ).clamp(0, 1)
    return low_sum / w + agreement * high


def image_bands(camera, device):
    rgb = camera.image.permute(1, 2, 0).to(device=device, dtype=torch.float32) * 255
    low = torch.from_numpy(cv2.GaussianBlur(rgb.cpu().numpy(), (5, 5), 1.0)).to(device)
    return rgb, low


def return_dc(field, xyz, leaf, dc):
    """Evaluate the vertex color prior once per measured return, before view selection."""
    from src.lidar_ray_loss import trilinear_weights

    out = torch.zeros_like(xyz)
    for start in range(0, len(xyz), 250000):
        sl = slice(start, start + 250000)
        valid = leaf[sl] >= 0
        ids = leaf[sl][valid].long()
        local = (xyz[sl][valid] - field.minimum[ids]) / field.size[ids]
        weights = trilinear_weights(local)
        out[sl][valid] = (weights[..., None] * dc[field.keys[ids]]).sum(1).clamp(0, 255)
    return out


def observe(
    camera,
    pose,
    xyz,
    leaf,
    k,
    dc,
    sizes,
    reach,
    field,
    kernel,
    *,
    bands=None,
    per_return=False,
    diagnostic=None,
):
    """Assess visibility on the camera-to-return ray, without rendering a depth map."""
    device = xyz.device
    rgb, low = image_bands(camera, device) if bands is None else bands
    h, w = rgb.shape[:2]
    p = torch.as_tensor(pose, device=device, dtype=torch.float32)
    origin = torch.as_tensor(
        np.linalg.inv(pose)[:3, 3], device=device, dtype=torch.float64
    )
    for start in range(0, len(xyz), 4000000):
        local = xyz[start : start + 4000000] @ p[:3, :3].T + p[:3, 3]
        x, y, z = local.unbind(1)
        u = (x / z * k[0, 0] + k[0, 2]).round().int()
        v = (y / z * k[1, 1] + k[1, 2]).round().int()
        ids = torch.where(
            (z > 0)
            & (u >= 0)
            & (u < w)
            & (v >= 0)
            & (v < h)
            & ((local * local).sum(1) <= reach**2)
        )[0]
        for ii in ids.split(65536):
            if not len(ii):
                continue
            idx = ii + start
            pix = (v[ii], u[ii])
            vec = xyz[idx].double() - origin
            dist = vec.norm(dim=1)
            r = dist.float()
            key = leaf[idx].long()
            foot = z[ii] / min(k[0, 0], k[1, 1])
            tol = torch.where(
                key >= 0,
                RANGE_SIGMA_M + torch.minimum(sizes[key], RANGE_SIGMA_M + 2 * foot),
                MULTIVIEW_DEPTH_TOLERANCE_M,
            )
            band = (tol * r / z[ii]).clamp(0.06, 0.24)
            vh = integrate(
                kernel,
                field,
                origin.expand_as(vec).contiguous(),
                (vec / dist[:, None]).contiguous(),
                r,
                band,
            )
            image = rgb[pix]
            if dc is None:
                match = 1.0
            else:
                prior = dc[idx if per_return else key]
                match = torch.where(
                    key >= 0, 1 / (1 + (image - prior).abs().mean(1) / 64), 1.0
                )
            if diagnostic is not None:
                diagnostic(pix, r, vh)
            weight = ray_weight(r, match, vh)
            keep = weight > torch.finfo(torch.float32).eps
            yield idx[keep], weight[keep], image[keep], low[pix][keep]


def surface_axes(model, field):
    """Dominant axis of the trilinear density gradient at each leaf center."""
    axes = torch.empty(len(field.keys), device=field.keys.device, dtype=torch.long)
    for keys, dst in zip(field.keys.split(400000), axes.split(400000)):
        corners = model._geo_grid_pts.flatten()[keys].reshape(-1, 2, 2, 2)
        gradient = torch.stack(
            [corners.diff(dim=d).flatten(1).sum(1) for d in (1, 2, 3)], dim=1
        )
        dst.copy_(gradient.abs().argmax(1))
    return axes


def surface_groups(xyz, lower, leaf, axes):
    cell = ((xyz - lower) / SURFACE_WIDTH_M).floor().long() + 2**18
    if cell.min() < 0 or cell.max() >= 2**19:
        raise ValueError("Surface cell outside the local table domain")
    spatial = (cell[:, 0] << 38) | (cell[:, 1] << 19) | cell[:, 2]
    key = (spatial << 2) | axes[leaf.long().clamp_min(0)]
    key[leaf < 0] = -1  # isolated sentinel; never used to transfer texture
    keys, group = torch.unique(key, return_inverse=True)
    return group, len(keys)


def spatial_blocks(xyz, lower, limit):
    """Keep an entire surface cell in one GPU batch, preserving output order."""
    if len(xyz) <= limit:
        yield slice(None)
        return
    # Sort only if the complete cloud would exceed the GPU memory budget.
    keys = np.zeros(len(xyz), np.int64)
    for d in range(3):
        coord = (
            np.floor((xyz[:, d] - lower[d]) / SURFACE_WIDTH_M).astype(np.int64)
            + 2**18
        )
        if coord.min() < 0 or coord.max() >= 2**19:
            raise ValueError("Surface cell outside the local table domain")
        keys = (keys << 19) | coord
    order = np.argsort(keys, kind="stable")
    keys = keys[order]
    start = 0
    while start < len(order):
        stop = min(start + limit, len(order))
        if stop < len(order) and keys[stop] == keys[stop - 1]:
            split = int(keys.searchsorted(keys[stop]))
            stop = (
                split
                if split > start
                else int(keys.searchsorted(keys[stop], side="right"))
            )
        yield order[start:stop]
        start = stop


def sample_texture(residual, xyz, pose, k):
    """Bilinear high-frequency RGB at the continuous projection of a visible point."""
    p = torch.as_tensor(pose, device=xyz.device, dtype=xyz.dtype)
    x, y, z = (xyz @ p[:3, :3].T + p[:3, 3]).unbind(1)
    h, w = residual.shape[:2]
    uv = torch.stack(
        (
            (x / z * k[0, 0] + k[0, 2]) * 2 / max(w - 1, 1) - 1,
            (y / z * k[1, 1] + k[1, 2]) * 2 / max(h - 1, 1) - 1,
        ),
        1,
    )
    return torch.nn.functional.grid_sample(
        residual.permute(2, 0, 1)[None],
        uv[None, None],
        mode="bilinear",
        align_corners=True,
        padding_mode="border",
    )[0, :, 0].T


def color_block(
    model,
    field,
    kernel,
    xyz,
    dc,
    sizes,
    k,
    reach,
    cameras,
    poses,
    train_ids,
    *,
    axes=None,
    stats=None,
    diagnostic=None,
):
    device = dc.device if dc is not None else sizes.device
    xyz = torch.from_numpy(xyz).to(device)
    leaf = torch.full((len(xyz),), -1, dtype=torch.int32, device=device)
    for start in range(0, len(xyz), 500000):
        pts = xyz[start : start + 500000]
        # Match the octree's float32 index calculation. A point just below
        # the upper bound may round to exactly one after normalization.
        unit = (pts - model.scene_min) * (1 / model.scene_extent)
        inside = ((unit >= 0) & (unit < 1)).all(1)
        leaf[start : start + len(pts)][inside] = field.lookup(pts[inside]).int()
    per_return = dc is not None and getattr(model, "color_layout", None) == "corner_sh0"
    if per_return:
        dc = return_dc(field, xyz, leaf, dc)
    if axes is None:
        axes = surface_axes(model, field)
    group, n = surface_groups(xyz, model.scene_min, leaf, axes)
    peak = xyz.new_zeros(n)
    owner = torch.full((n,), -1, dtype=torch.int32, device=device)
    sampled = torch.full_like(leaf, -2)
    texture = torch.zeros_like(xyz)
    # Stream source frames. Storage grows with measured points, never point-view pairs.
    total = xyz.new_zeros(len(xyz))
    best = torch.zeros_like(total)
    absolute = torch.zeros_like(total)
    low_sum = torch.zeros_like(xyz)
    high_sum = torch.zeros_like(xyz)
    second = torch.zeros_like(total, dtype=torch.bool)
    source = torch.full_like(leaf, -2)
    for order, frame in enumerate(train_ids):
        if order % 25 == 0:
            print(
                f"[SVColor] Ray visibility, training view {order+1}/{len(train_ids)}",
                flush=True,
            )
        camera = cameras[frame]
        bands = image_bands(camera, device)
        score = torch.zeros_like(peak)
        visible = []
        for idx, weight, image, low in observe(
            camera,
            poses[frame],
            xyz,
            leaf,
            k,
            dc,
            sizes,
            reach,
            field,
            kernel,
            bands=bands,
            per_return=per_return,
            diagnostic=None if diagnostic is None else diagnostic.get(int(frame)),
        ):
            second[idx] |= total[idx] > 0
            total[idx] += weight
            low_sum[idx] += weight[:, None] * low
            high = image - low
            high_sum[idx] += weight[:, None] * high
            absolute[idx] += weight * high.abs().mean(1)
            chosen = weight > best[idx]
            best[idx] = torch.maximum(best[idx], weight)
            source[idx] = torch.where(chosen, int(frame), source[idx])
            score.scatter_add_(0, group[idx], weight)
            visible.append(idx)
        if not visible:
            continue
        improved = score > peak
        owner[improved] = int(frame)
        peak = torch.maximum(peak, score)
        # A new winning camera may not see every return in the group. Keep the
        # sampling frame per point so stale residuals cannot cross occlusions.
        idx = torch.cat(visible)
        selected = idx[improved[group[idx]] & (leaf[idx] >= 0)]
        sampled[selected] = int(frame)
        texture[selected] = sample_texture(
            bands[0] - bands[1], xyz[selected], poses[frame], k
        )
    use = (leaf >= 0) & (sampled == owner[group])
    if stats is not None:
        stats["surface_groups"] += int((peak > 0).sum()) - int(
            bool(((leaf < 0) & (total > 0)).any())
        )
        stats["surface_texture_points"] += int(use.sum())
        stats["changed_texture_source"] += int((use & (source != sampled)).sum())
    source[use] = sampled[use]
    for start in range(0, len(xyz), 500000):
        sl = slice(start, start + 500000)
        fallback = fuse_texture(low_sum[sl], high_sum[sl], absolute[sl], total[sl])
        local = low_sum[sl] / total[sl, None].clamp_min(1.0e-12) + texture[sl]
        low_sum[sl] = torch.where(use[sl, None], local, fallback)
    return tuple(t.cpu().numpy() for t in (leaf, total, second, source, low_sum))


@torch.no_grad()
def export_field_colors(
    root,
    model,
    meta,
    train_ids,
    cameras,
    poses,
    policy,
    *,
    returns=None,
    use_dc=True,
    diagnostic=None,
):
    from src.lidar_geometry import GeometryRayField
    from src.utils.activation_utils import shzero2rgb

    started = perf_counter()
    root = Path(root)
    trajectory = root / "lidar_poses.txt"
    if len(set(train_ids)) != len(train_ids) or not len(train_ids):
        raise ValueError("Need unique training camera indices")
    reach = float(policy["coloring_max_range"])
    if not np.isfinite(reach) or reach <= 0:
        raise ValueError("Invalid source range")
    if returns is None:
        _, parts = load_world_scans(meta, [trajectory], full_capture=True)
        xyz = np.concatenate(parts.pop(trajectory)).astype(np.float32, copy=False)
    else:
        # Offline recoloring can reuse the exact measured XYZ of a completed run.
        xyz = np.ascontiguousarray(returns, dtype=np.float32)
    k = np.asarray(meta["intrinsics"])
    field = GeometryRayField(model, far=reach + 1.0)
    kernel = build()
    dc_table = shzero2rgb(model.sh0) * 255 if use_dc else None
    if use_dc and getattr(model, "color_layout", None) != "corner_sh0":
        dc_table.clamp_(0, 255)
    sizes = model.vox_size.detach().flatten()
    leaf = np.empty(len(xyz), np.int32)
    total = np.empty(len(xyz), np.float32)
    second_view = np.empty(len(xyz), bool)
    source = np.empty(len(xyz), np.int32)
    color = np.empty_like(xyz)
    axes = surface_axes(model, field)
    stats = dict(surface_groups=0, surface_texture_points=0, changed_texture_source=0)
    block = 26000000
    if sizes.is_cuda:
        # Reserve memory for octree traversal, ray intervals and native rendering.
        free, _ = torch.cuda.mem_get_info(sizes.device)
        block = min(block, max(500000, (free - 2 * 1024**3) // 160))
    for sl in spatial_blocks(
        xyz, model.scene_min.detach().cpu().numpy().reshape(3), block
    ):
        leaf[sl], total[sl], second_view[sl], source[sl], color[sl] = color_block(
            model,
            field,
            kernel,
            xyz[sl],
            dc_table,
            sizes,
            k,
            reach,
            cameras,
            poses,
            train_ids,
            axes=axes,
            stats=stats,
            diagnostic=diagnostic,
        )
    observed = (total > 0) & ((leaf >= 0) | second_view)
    first_pass_count = int(observed.sum())
    single_view_without_leaf = int(((total > 0) & ~observed).sum())
    source[~observed] = -2
    color[~observed] = 0
    del field, kernel, dc_table, axes, total, second_view
    from src.layered_visibility import recover_samples, RGB_TOLERANCE

    added, frames, packed, recovery = recover_samples(
        model, meta, poses, train_ids, xyz, ~observed, reach
    )
    source[added] = frames
    for channel, shift in enumerate((16, 8, 0)):
        color[added, channel] = (packed >> shift) & 255
    observed[added] = True
    if not observed.any():
        raise ValueError("No training-view colors supported by the final field")
    folder = root / "field_coloring"
    folder.mkdir(exist_ok=True)
    report = dict(
        protocol=COLORING_PROTOCOL,
        appearance_prior=getattr(model, "color_layout", "voxel") if use_dc else None,
        visibility="transmittance before return and local termination mass",
        min_transmittance=MIN_TRANSMITTANCE,
        min_termination_mass=MIN_TERMINATION_MASS,
        detail="multi-view low frequencies + bilinear texture from dominant surface view",
        surface_width_m=SURFACE_WIDTH_M,
        **stats,
        fallback="weighted high-frequency agreement",
        fallback_points=first_pass_count - stats["surface_texture_points"],
        first_pass_observed=first_pass_count,
        recovery=dict(**recovery, rgb_channel_tolerance=RGB_TOLERANCE,
                      visibility="full-cloud Z-buffer winner and transmittance before return",
                      color="majority of at least two distinct training views; nearest tied winner"),
        source_frame="surface texture camera, strongest first-pass observation, or recovery RGB camera",
        measured_returns=len(xyz),
        observed=int(observed.sum()),
        observed_with_leaf=int((observed & (leaf >= 0)).sum()),
        observed_without_leaf=int((observed & (leaf < 0)).sum()),
        single_view_without_leaf=single_view_without_leaf,
        no_leaf_required_views=2,
        no_leaf_axial_half_band_m=MULTIVIEW_DEPTH_TOLERANCE_M,
        color_source="training_rgb_only",
        unknown=int((~observed).sum()),
        source_train_ids=np.asarray(train_ids).tolist(),
        source_range_m=reach,
        trajectory=str(trajectory),
        seconds_before_write=perf_counter() - started,
    )
    with TemporaryDirectory(dir=folder) as tmp:
        tmp = Path(tmp)
        write_points(tmp / "colored.pcd", xyz, color, source, observed)
        write_points(tmp / "unknown.pcd", xyz, color, source, ~observed)
        (tmp / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        for name in ("colored.pcd", "unknown.pcd", "report.json"):
            (tmp / name).replace(folder / name)
    print(
        "[SVColor] Field-colored measured returns",
        {k: v for k, v in report.items() if k != "source_train_ids"},
        flush=True,
    )
    return report
