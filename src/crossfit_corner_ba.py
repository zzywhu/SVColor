"""Cross-view corner radiance fitting and analytically differentiated RGB factors for BA."""
import numpy as np
import torch

from src.corner_ray_pose import camera_rays
from src.utils.activation_utils import rgb2shzero


def audit_pixels(pixels, ids):
    """Reserve disjoint 8x8 pixel tiles in each native view for RGB scoring."""
    return (pixels[..., 0] // 8 + 3 * (pixels[..., 1] // 8) + ids[:, None]) % 8 == 0


@torch.no_grad()
def ray_basis(field, poses, pixels, k):
    """Corner coefficients of the frozen-density ray integral and its remaining transmittance."""
    origin, direction = camera_rays(poses, pixels, k)
    offsets, rows, leaves = field.trace(origin, direction)
    device = field.keys.device
    o, d = [
        torch.as_tensor(a, device=device, dtype=field.density.dtype)
        for a in (origin, direction)
    ]
    if not len(rows):
        return (
            rows,
            field.keys[leaves],
            o.new_zeros((0, 8)),
            o.new_ones(len(o)),
            o.new_zeros(len(o)),
        )
    interp, weights, trans = field.quadrature(o, d, (offsets, rows, leaves))
    coeff = (interp * weights[:, :, None]).sum(1)
    leaf_range = (
        (field.minimum[leaves] + 0.5 * field.size[leaves] - o[rows]) * d[rows]
    ).sum(1)
    segment_mass = weights.sum(1)
    depth = o.new_zeros(len(o)).index_add_(0, rows, leaf_range * segment_mass) / (
        1 - trans
    ).clamp_min(1e-6)
    return rows, field.keys[leaves], coeff, trans, depth


@torch.no_grad()
def fit_corners(field, images, poses, train_ids, pixels_per_view, epochs, seed):
    """Preconditioned residual backprojection for the RGB volume-rendering equation."""
    rng = np.random.default_rng(seed)
    device = field.keys.device
    rgb = torch.full((field.model.num_grid_pts, 3), 0.5, device=device)
    exposure = torch.zeros(len(rgb), device=device)
    c2w = np.linalg.inv(poses)
    for epoch in range(epochs):
        correction = torch.zeros_like(rgb)
        mass = torch.zeros_like(exposure)
        order = rng.permutation(train_ids)
        for idx in range(0, len(order), 4):
            ids = order[idx : idx + 4]
            pixels, target = images.sample(ids, pixels_per_view, rng)
            rows, keys, weights, trans, _ = ray_basis(field, c2w[ids], pixels, images.k)
            rendered = (0.5 * trans[:, None]).expand(-1, 3).clone()
            rendered.index_add_(0, rows, (weights[:, :, None] * rgb[keys]).sum(1))
            residual = target.reshape(-1, 3) - rendered
            robust = (
                (1 + (residual.square().mean(1) / 0.08**2)).rsqrt() if epoch else 1.0
            )
            fit = torch.as_tensor(~audit_pixels(pixels, ids).ravel(), device=device)
            factor = (trans < 0.3) * robust * fit
            weights *= factor[rows, None]
            flat = keys.flatten()
            mass.index_add_(0, flat, weights.flatten())
            correction.index_add_(
                0, flat, (weights[:, :, None] * residual[rows, None]).reshape(-1, 3)
            )
        rgb = (rgb + correction / mass.clamp_min(0.1)[:, None]).clamp(0, 1)
        exposure += mass
    return rgb2shzero(rgb), exposure


class CrossFitPhoto:
    def __init__(self, field, images, poses, colors, count, seed, audit=False):
        self.field, self.colors, self.k = field, colors, images.k
        self.batches = []
        rng = np.random.default_rng(seed)
        c2w = np.linalg.inv(poses)
        for start in range(0, len(poses), 4):
            for fold in range(2):
                ids = np.arange(start, min(start + 4, len(poses)))
                ids = ids[ids % 2 == fold]
                if not len(ids):
                    continue
                # Select well-supported pixels once. All line-search candidates use the same residuals.
                pixels, target = images.sample(ids, count * 5, rng)
                u, v = pixels.transpose(2, 0, 1)
                neighbours = pixels.copy()
                neighbours[..., 0] = np.minimum(u + 2, images.width - 1)
                neighbours[..., 1] = np.minimum(v + 2, images.height - 1)
                rows, keys, weights, trans, depth = ray_basis(
                    field, c2w[ids], pixels, self.k
                )
                _, _, _, trans2, depth2 = ray_basis(field, c2w[ids], neighbours, self.k)
                coverage = trans.new_zeros(len(trans)).index_add_(
                    0, rows, (weights * (colors[fold][1][keys] > 0.15)).sum(1)
                )
                visible = (
                    (trans < 0.2)
                    & (trans2 < 0.2)
                    & (coverage > 0.7 * (1 - trans))
                    & ((depth - depth2).abs() < 0.08 + 0.01 * depth)
                )
                rgb = images.images[ids[:, None], v, u].astype(float)
                horizontal = images.images[ids[:, None], v, neighbours[..., 0]].astype(
                    float
                )
                vertical = images.images[ids[:, None], neighbours[..., 1], u].astype(
                    float
                )
                contrast = np.maximum(
                    abs(rgb - horizontal).mean(2), abs(rgb - vertical).mean(2)
                )
                valid = visible.cpu().numpy().reshape(u.shape) & (contrast >= 3.0)
                valid &= audit_pixels(pixels, ids) == audit
                # Keep rectangular ray batches, with a fixed Boolean mask for surplus samples.
                kept = [np.flatnonzero(row)[:count] for row in valid]
                width = max(map(len, kept))
                if width:
                    idx = np.zeros((len(ids), width), dtype=int)
                    mask = np.zeros_like(idx, dtype=bool)
                    for i, sel in enumerate(kept):
                        idx[i, : len(sel)], mask[i, : len(sel)] = sel, True
                    which = np.arange(len(ids))[:, None]
                    self.batches.append(
                        (ids, fold, pixels[which, idx], target[which, idx], mask)
                    )
        if not self.batches:
            raise ValueError("No independently supported photometric factors")

    def evaluate(self, poses, jacobian):
        c2w = np.linalg.inv(poses)
        errors, derivatives, camera_ids = [], [], []
        for ids, fold, pixels, target, mask in self.batches:
            with torch.set_grad_enabled(jacobian):
                output = self.field.render(
                    c2w[ids],
                    pixels,
                    self.k,
                    self.colors[fold][0],
                    "corner",
                    jacobian=jacobian,
                )
            errors.append(
                (output[0] - target).detach().cpu().numpy()[mask].reshape(-1) / 0.06
            )
            if jacobian:
                # World centre and orientation increments from a left increment of world-to-camera.
                world = output[2].cpu().numpy()
                rotation = c2w[ids, :3, :3][:, None]
                local = -np.concatenate(
                    (world[..., 3:] @ rotation, world[..., :3] @ rotation), axis=-1
                )
                derivatives.append(local[mask].reshape(-1, 6) / 0.06)
                camera_ids.append(
                    np.repeat(np.broadcast_to(ids[:, None], mask.shape)[mask], 3)
                )
        return (
            np.concatenate(errors),
            np.concatenate(derivatives) if jacobian else None,
            np.concatenate(camera_ids) if jacobian else None,
        )
