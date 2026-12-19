"""Guard multi-view surface updates using their measured photometric decrease."""
import copy

import torch

from src.corner_schedule import surface_validation


def center(t, x, w):
    shape = (-1,) + (1,) * (x.ndim - 1)
    return x - (t.sum_points(x * w.view(shape)) / t.sum_points(w).clamp_min(1e-9).view(shape))[t.p]


def common_stats(t, a, b, valid):
    # Each retained track uses the same cameras and frozen IRLS weights on both sides.
    keep = valid & (t.sum_points(valid.double())[t.p] >= 2)
    if not bool(keep.any()):
        raise ValueError("No common observations")
    w = keep.double() * torch.rsqrt(1 + center(t, a, keep.double()).square().mean(1) / t.delta**2)
    old = center(t, a, w)
    new = center(t, b, w)
    return keep, w, old, new


def energy(e, w):
    return float((w * e.square().sum(1)).sum())


def measure_trial(t, p, candidate):
    a, valid = t.project(p)[:2]
    b, other = t.project(candidate)[:2]
    shared = valid & other
    if not bool((t.sum_points(shared.double()) >= 2).any()):
        return dict(change_pct=0.0, kept=0.0)
    keep, w, e, f = common_stats(t, a, b, shared)
    baseline = energy(e, w)
    return dict(
        change_pct=100 * (energy(f, w) / baseline - 1) if baseline > 0 else 0.0,
        kept=float(keep.double().sum() / valid.sum()),
    )


def guarded_step(s, t, p, level, edge, cfg):
    """Propose and verify an update without mutating the current MLP."""
    guard = surface_validation()
    H, g, st = t.system(p, True)
    trials = []
    for method in guard["candidates"]:
        if method == "tangent":
            h, v = H, g
        elif method == "combined":
            A, b, _ = t.system(p, False)
            w = guard["combined_weight"]
            h, v = H * (1 - w) + A * w, g * (1 - w) + b * w
        else:
            h, v = A, b
        # advance() updates the MLP in place. Only commit accepted trials.
        trial_s = copy.deepcopy(s)
        raw = trial_s.advance(p, h, v, level, *cfg["freedom"][4 - level], units=[0.3] * 3 + [2.0] * 3)
        candidate, update = trial_s.apply(p, raw, level, edge, cfg["depth_m"])
        test = measure_trial(t, p, candidate)
        trials.append(dict(model=method, **test))
        if test["change_pct"] < 0 and test["kept"] >= guard["retained_min"]:
            return trial_s, candidate, st, dict(**update, trials=trials, chosen=method)
    raise RuntimeError(f"No decreasing step at L{level}: {trials}")


def radial_coeff(t, p):
    # Estimate log brightness change versus squared normalized image radius
    # after removing per-track DC, using ONLY the pose under test.
    a, valid, q = t.project(p)[:3]
    r2 = (q[:, :2] / torch.where(valid[:, None], q[:, 2:], 1.0)).square().sum(1)
    ok = valid & (a.mean(1) > 0.03) & (a.max(1).values < 0.95)
    ok &= t.sum_points(ok.double())[t.p] >= 2
    w = ok.double()
    X = center(t, r2, w)
    y = center(t, a.mean(1).clamp_min(0.03).log(), w)
    if (w * X.square()).sum() <= 1e-12:
        # The views do not provide radial parallax. Leave this band uncorrected.
        return dict(log_slope=0.0, slope_ols=0.0, corr=None, n=int(w.sum()), identifiable=False)
    W = w
    for _ in range(5):
        b = (W * X * y).sum() / (W * X**2).sum()
        W = w * torch.rsqrt(1 + ((y - X * b) / 0.15).square())
    a_slope = float((w * X * y).sum() / (w * X**2).sum())
    cf = float(
        (w * X * y).sum() / ((w * X.square()).sum() * (w * y.square()).sum()).sqrt().clamp_min(1e-30)
    )
    return dict(log_slope=float(b), slope_ols=a_slope, corr=cf, n=int(w.sum()))


def correct(t, beta):
    """Apply a single fitted radial coefficient to the optimization band only."""
    v, u = torch.meshgrid(
        torch.arange(t.image.shape[1], device=t.image.device),
        torch.arange(t.image.shape[2], device=t.image.device),
        indexing="ij",
    )
    r2 = ((u.double() - t.k[0, 2]) / t.k[0, 0]).square() + (
        (v.double() - t.k[1, 2]) / t.k[1, 1]
    ).square()
    t.image = t.image * torch.exp(-beta * r2)[None, :, :, None]
