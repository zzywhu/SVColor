"""Select half-step corner color functions using fixed-density camera rays."""
import json

import numpy as np
import torch

from src.corner_schedule import RAYS
from src.corner_variable_projection import CornerPhoto, CornerSystem
from src.hierarchical_dc import Detail


class DetailPhoto(CornerPhoto):
    """Original trilinear SH0 plus a shared residual basis on selected leaves."""

    def __init__(self, rays, detail):
        super().__init__(rays.field, rays.k, rays.ids, rays.pixels, rays.target, rays.scale, rays.ridge)
        self.detail = detail
        self.offset = self.field.model._geo_grid_pts.numel()
        self.dc_count = self.offset + detail.count

    def batches(self, poses, grad=False):
        for i, sl, o, d, row, leaf, a, t, interp, w in super().batches(
            poses, grad, leaf_ids=True, quadrature=True
        ):
            r, k, v = self.detail.lift(row, leaf, interp, w)
            yield (i, sl, o, d, torch.cat((row, r)),
                   torch.cat((self.field.keys[leaf], k + self.offset)), torch.cat((a, v)), t)


@torch.no_grad()
def transfer(fit, check, poses, detail):
    # Fit the original colors on one fold, then only the new residual modes.
    coarse, error, _ = fit.fit(poses)
    rows, keys, coeff = [], [], []
    for i, _, _, _, row, leaf, _, _, interp, w in fit.batches(poses, quadrature=True):
        r, k, v = detail.lift(row, leaf, interp, w)
        valid = v != 0
        rows.append(r[:, None].expand_as(k)[valid] + i)
        keys.append(k[valid])
        coeff.append(v[valid])
    system = CornerSystem(torch.cat(rows), torch.cat(keys), torch.cat(coeff), len(error), fit.ridge)
    delta, _, _, rel = system.fit(-error)
    if not np.isfinite(rel) or rel > 0.002:
        raise ArithmeticError(f"Detail solve stationarity {rel}")
    fine = error.new_zeros((detail.count, 3))
    fine[system.keys] = delta
    # Apportion each check ray's reduction in squared error by termination mass.
    field = fit.field
    stats = error.new_zeros((len(field.keys), 2))
    for _, sl, _, _, row, leaf, a, _, interp, w in check.batches(poses, quadrature=True):
        residual = 0.5 - check.target[sl]
        residual.index_add_(0, row, (a[..., None] * coarse[field.keys[leaf]]).sum(1))
        r, k, v = detail.lift(row, leaf, interp, w)
        corrected = residual.index_add(0, r, (v[..., None] * fine[k]).sum(1))
        gain = (residual.square() - corrected.square()).sum(1)
        mass = a.sum(1)
        stats.index_add_(0, leaf, torch.stack((mass, mass * gain[row]), 1))
    return stats


def ray_leverage(jacobian, ids):
    """Per-ray trace(J H^+ J^T) with H computed separately for each camera.

    This is a frozen-color proxy for pose information, not the Schur complement.
    A full-rank camera contributes a total score of six, regardless of RGB scale.
    """
    _, group = torch.unique(torch.as_tensor(ids, device=jacobian.device), return_inverse=True)
    gram = jacobian.double().transpose(1, 2) @ jacobian.double()
    normal = gram.new_zeros((int(group.max()) + 1, 6, 6)).index_add_(0, group, gram)
    inverse = torch.linalg.pinv(normal, hermitian=True, rtol=1.e-9)
    return (gram * inverse[group]).sum((1, 2)).clamp_min(0).to(jacobian.dtype)


@torch.no_grad()
def refit_sensitivity(jacobian, ids, system, *, repeats=4):
    """Estimate image sensitivity after eliminating native corner colors.

    B = J blockdiag(H_i^{-1/2}), P = I - A (A' A + ridge I)^{-1} A'.
    Estimate row-block Frobenius energies of PB using six columns at a time.
    Random signs decorrelate different cameras, while keeping all six
    whitened directions per camera. This scores only image rows, not the
    color penalty term of the full reduced Hessian.
    """
    ids = torch.as_tensor(ids, device=jacobian.device)
    n = int(ids.max()) + 1
    h = torch.zeros((n, 6, 6), device=ids.device, dtype=torch.double)
    for block, group in zip(jacobian.split(65536), ids.split(65536)):
        j = block.double()
        h.index_add_(0, group, j.transpose(1, 2) @ j)
    e, u = torch.linalg.eigh(h)
    inv = torch.where(e > e.amax(1, keepdim=True) * 1.e-9, e.rsqrt(), 0.)
    basis = (u * inv[:, None, :]).to(jacobian.dtype)
    white = torch.bmm(jacobian, basis[ids])
    total = jacobian.new_zeros(len(ids))
    rng = torch.Generator(device=ids.device).manual_seed(11639)
    for _ in range(repeats):
        signs = jacobian.new_empty((n, 6)).bernoulli_(.5, generator=rng).mul_(2).sub_(1)
        rhs = (white * signs[ids, None, :]).flatten(1)
        _, error, _, rel = system.fit(rhs)
        if not np.isfinite(rel) or rel > .002:
            raise ArithmeticError(f"Color sensitivity solve residual {rel}")
        total.add_(error.square().sum(1))
    return total / repeats


def budget_prefix(lookup, order, budget):
    """Longest ranked prefix whose union of nonzero detail keys fits the budget."""
    if budget <= 0:
        raise ValueError("Expected a positive detail vertex budget")
    keys = lookup[order].long()
    first = torch.full((int(keys.max()) + 1,), len(order), dtype=torch.long, device=keys.device)
    rank = torch.arange(len(order), device=keys.device)[:, None].expand_as(keys)
    first.scatter_reduce_(0, keys.flatten(), rank.flatten(), reduce='amin')
    cost = torch.bincount(first[1:], minlength=len(order) + 1)[:-1].cumsum(0)
    return order[cost <= budget]


def above_uniform(score, candidates):
    """Largest gap between ranked cumulative mass and a uniform allocation."""
    if not candidates.any():
        return candidates
    return candidates & (score > score[candidates].double().mean().to(score.dtype))


def view_diversity(leaf, camera, mass, n):
    """Probability that two optical contributions come from different views.

    Coalesce repeated observations before measuring view diversity, including
    rays split across compute batches. One camera alone contributes zero.
    """
    pair, inverse = torch.unique(camera.long() * n + leaf, return_inverse=True)
    votes = mass.new_zeros(len(pair)).index_add_(0, inverse, mass)
    cells = pair % n
    sums = mass.new_zeros(n).index_add_(0, cells, votes)
    squares = mass.new_zeros(n).index_add_(0, cells, votes.square())
    return torch.where(sums > 0, 1 - squares / sums.square().clamp_min(1.e-24), 0).clamp(0, 1)


def projected_support(size, z, focal):
    """Approximate projected area of the half-size cell, in pixel units."""
    return torch.where(z > 0, (focal * size * .5 / z.clamp_min(1.e-6)).square().clamp_max(1.), 0.)


@torch.no_grad()
def select_detail(field, meta, train, poses, k, images, out, *, mode='adaptive', fraction=.05,
                  corner_budget=None, retained=None, save_probe=True, support_budget=False):
    from src.corner_sampling import sample

    if fraction is not None and not 0 < fraction <= 1:
        raise ValueError("Expected a leaf fraction in (0, 1]")
    soft = mode in ('soft', 'resolved', 'multiscale')
    pose_score = soft or mode in ('information', 'refit')
    if not pose_score and mode not in ('support', 'adaptive', 'random'):
        raise ValueError(mode)
    # No GT poses or evaluation scores enter selection. The two sets of
    # camera IDs are disjoint and interleaved along the trajectory.
    probe, _ = sample(field, meta, train, poses, 4 * RAYS, k, images, seed=16371)
    folds = []
    for parity in (0, 1):
        mask = probe.ids % 2 == parity
        folds.append(CornerPhoto(field, k, probe.ids[mask], probe.pixels[mask],
                                 probe.target[mask], probe.scale, probe.ridge))
    h = field.extent / (1 << field.max_level)
    finest = field.size.flatten() < 1.5 * h
    arrays = {}
    if soft:
        obs = []
        visible_info = field.minimum.new_zeros(len(finest))
        depth_axis = torch.as_tensor(poses[:, 2], device=finest.device, dtype=field.minimum.dtype)
        size = field.size.flatten()
        centers = field.minimum + .5 * size[:, None]
        focal = float(np.sqrt(k[0, 0] * k[1, 1]))
    if mode != 'adaptive':
        support = field.minimum.new_zeros((2, len(finest)))
        information = torch.zeros_like(support)
        if mode == 'refit':
            from src.dc_schur import enable

            enable(probe)
            colors, _, _ = probe.fit(poses)
            with torch.enable_grad():
                _, jac = probe.predict(poses, colors, grad=True)
            sensitivity = refit_sensitivity(jac, probe.ids, probe.linear_system)
            del jac, probe.linear_system
        elif pose_score:
            colors, _, _ = probe.fit(poses)
        for i, fold in enumerate(folds):
            if soft:
                ids = torch.as_tensor(fold.ids, device=finest.device)
            if pose_score and mode != 'refit':
                with torch.enable_grad():
                    _, jac = fold.predict(poses, colors, grad=True)
                leverage = ray_leverage(jac, fold.ids)
            elif mode == 'refit':
                leverage = sensitivity[torch.as_tensor(probe.ids % 2 == i, device=sensitivity.device)]
            for _, sl, _, _, row, leaf, coeff, _ in fold.batches(poses, leaf_ids=True):
                mass = coeff.sum(1)
                support[i].index_add_(0, leaf, mass)
                if pose_score:
                    contribution = mass * leverage[sl][row]
                    information[i].index_add_(0, leaf, contribution)
                    if soft:
                        cam = ids[sl][row]
                        obs.append((leaf, cam, mass))
                        axis = depth_axis[cam]
                        z = (axis[:, :3] * centers[leaf]).sum(1) + axis[:, 3]
                        visible_info.index_add_(0, leaf, contribution * projected_support(size[leaf], z, focal))
        if pose_score:
            arrays['information'] = information.cpu().numpy()
    else:
        virtual = Detail.from_mask(field, finest)
        stats = torch.stack([transfer(folds[1-i], folds[i], poses, virtual) for i in (0, 1)])
        support, gain = stats.unbind(2)
    eligible = finest & (support.amin(0) >= 2)
    arrays['support'] = support.cpu().numpy()
    if soft:
        diversity = view_diversity(*(torch.cat(x) for x in zip(*obs)), len(finest))
        del obs
        score = (information.sum(0) if mode == 'soft' else visible_info) * diversity
        candidates = score > 0
        if mode != 'multiscale':
            candidates &= finest
        arrays.update(diversity=diversity.cpu().numpy(), resolved_information=visible_info.cpu().numpy())
    elif mode != 'adaptive':
        candidates = eligible
        score = (information if pose_score else support).mean(0)
        if mode == 'random':
            # Independent of the image sampling and BA random streams.
            arrays['random_seed'] = 7129
            rng = torch.Generator(device=score.device).manual_seed(arrays['random_seed'])
            score = torch.rand(score.shape, generator=rng, device=score.device)
    else:
        candidates = eligible & (gain.amin(0) > 0)
        score = gain.mean(0)
        arrays['gain'] = gain.cpu().numpy()
    # Transfer the matched-budget protocol to unseen scenes. Estimate the
    # cost of a support-ranked prefix using this very probe, then spend that
    # many distinct vertices on the pose-ranked cells. No reference run needed.
    if support_budget:
        if mode != 'resolved' or fraction is None or corner_budget is not None:
            raise ValueError('Expected resolved selection with a support fraction')
        count = min(int(eligible.sum()), max(1, round(fraction * len(finest))))
        if count:
            mass = support.mean(0).masked_fill(~eligible, -torch.inf)
            ids = mass.argsort(descending=True, stable=True)[:count]
            mask = torch.zeros_like(eligible)
            mask[ids] = True
            corner_budget = Detail.from_mask(field, mask).count - 1
        else:
            # No dual-fold support. Retain the base grid.
            candidates = torch.zeros_like(candidates)
    candidate_count = int(candidates.sum())
    automatic = fraction is None and corner_budget is None
    if automatic:
        candidates = above_uniform(score, candidates)
    score = score.masked_fill(~candidates, -torch.inf)
    if retained is not None:
        if corner_budget is None or retained.shape != candidates.shape or retained.dtype != torch.bool:
            raise ValueError('Retained parents require a boolean mask and a cumulative corner budget')
        candidates = candidates | retained
        score = score.masked_fill(retained, torch.inf)
    order = score.argsort(descending=True, stable=True)[:int(candidates.sum())]
    if not automatic and corner_budget is None:
        order = order[:round(fraction * len(finest))]
    elif corner_budget is not None and len(order):
        if mode == 'resolved':
            # Each finest leaf contributes at least its unique cell center.
            order = order[:corner_budget]
            candidates = torch.zeros_like(candidates)
            candidates[order] = True
        order = budget_prefix(Detail.from_mask(field, candidates).lookup, order, corner_budget)
    count = len(order)
    active = torch.zeros_like(finest)
    active[order] = True
    if retained is not None and (retained & ~active).any():
        raise ValueError('Budget cannot retain existing detail')
    report = dict(mode=mode, automatic=automatic, fraction=fraction if corner_budget is None else None,
                  corner_budget=corner_budget, leaf_count=len(finest), finest_m=h, supported=int(eligible.sum()),
                  positive=candidate_count if mode == 'adaptive' else None, candidates=candidate_count, selected=count,
                  coarse=int((active & ~finest).sum()), below_old_gate=int((active & finest & ~eligible).sum()),
                  fold_cameras=[len(np.unique(f.ids)) for f in folds])
    if save_probe:
        np.savez_compressed(out/'selection.npz', selected=active.cpu().numpy(), **arrays)
    detail = Detail.from_mask(field, active) if count else None
    if detail is not None:
        detail.parents = active
    if corner_budget is not None and detail is not None:
        assert detail.count - 1 <= corner_budget
    report.update(detail_corners=detail.count-1 if count else 0,
                  incident_leaves=int(detail.use.sum()) if count else 0)
    if support_budget:
        report['support_budget_fraction'] = fraction
    (out/'selection.json').write_text(json.dumps(report, indent=2))
    print('Selection', report, flush=True)
    return detail
