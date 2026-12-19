"""Matrix-free solve of the coupled RGB corner and rig normal equations."""
import numpy as np
import torch
from scipy.sparse.linalg import splu


class SchurConvergenceError(ArithmeticError):
    """The finite linear step did not meet the residual check."""


@torch.no_grad()
def solve_coupled(normal, g, system, jac, ids, scale, color_grad, tol=1e-3, maxiter=72):
    """Use the complementary Schur system and back substitute for the rig.

    Coordinates are [pose, scale * delta_rgb]. J is the unscaled ray Jacobian.
    Extra rows in A are pose-independent. H includes tie, range, prior and LM.
    Eliminating H gives the same pose increment as eliminating color directly.
    """
    lu = splu(normal.tocsc())
    n = len(ids)
    ids = np.asarray(ids)
    cams = int(ids.max()) + 1
    dof = jac.shape[-1]
    grouped = np.array_equal(ids, np.repeat(np.arange(cams), n // cams))
    if grouped:
        blocks = jac.reshape(cams, -1, dof)
    else:
        idx = torch.as_tensor(ids, device=jac.device)

    def project(p):
        x = torch.as_tensor(p[: dof * cams], device=jac.device, dtype=jac.dtype).reshape(
            cams, dof, 1
        )
        if grouped:
            return torch.bmm(blocks, x).reshape(n, 3) * scale
        return torch.bmm(jac, x[idx]).squeeze(2) * scale

    def pull(y):
        if grouped:
            h = torch.bmm(blocks.transpose(1, 2), y[:n].reshape(cams, -1, 1))
        else:
            rows = (jac * y[:n, :, None]).sum(1)
            h = jac.new_zeros((cams, dof)).index_add_(0, idx, rows)
        b = np.zeros_like(g)
        b[: dof * cams] = h.flatten().double().cpu().numpy() * scale
        return b

    def lift(v):
        out = jac.new_zeros((system.a.shape[0], 3))
        out[:n] = project(v)
        return system.at @ out

    base = lu.solve(-g)
    rhs = -lift(base) - color_grad * scale

    def matvec(v):
        y = system.a @ v
        y[:n] -= project(lu.solve(pull(y)))
        return system.at @ y + system.ridge * v

    x = torch.zeros_like(rhs)
    r = rhs.clone()
    diag = system.diag[:, None]
    p = r / diag
    rz = (r * p).sum()
    norm = rhs.norm().clamp_min(1e-15)
    it = 0
    if float(rhs.norm()) > 1e-15:
        for it in range(1, 2 * maxiter + 1):
            hp = matvec(p)
            alpha = rz / (p * hp).sum().clamp_min(1.0e-30)
            x.add_(alpha * p)
            r.sub_(alpha * hp)
            if it % 4 == 0 and float(r.norm() / norm) < tol:
                break
            if it == maxiter:
                r = rhs - matvec(x)
                if float(r.norm() / norm) <= max(0.01, 5 * tol):
                    break
                p = r / diag
                rz = (r * p).sum()
                continue
            z = r / diag
            nr = (r * z).sum()
            p = z + p * (nr / rz.clamp_min(1e-30))
            rz = nr
    step = base - lu.solve(pull(system.a @ x))
    rel = float((rhs - matvec(x)).norm() / norm)
    if not np.isfinite(rel):
        raise FloatingPointError(f"Nonfinite Schur relative residual {rel}")
    if rel > max(0.01, 5 * tol):
        raise SchurConvergenceError(f"Schur relative residual {rel}")
    return step, dict(
        iterations=it,
        relative=rel,
        change=float(np.linalg.norm(step - base) / max(np.linalg.norm(base), 1.0e-15)),
    )


def high_precision_retry(original, events, *args):
    """Retry a rejected linear step without relaxing its relative residual check."""
    from types import SimpleNamespace
    try:
        return original(*args)
    except SchurConvergenceError as e:
        event = dict(rejected=str(e), recovered=False)
        events.append(event)
    normal, g, system, jac, ids, scale, color_grad = args
    precise = SimpleNamespace(a=system.a.double(), at=system.at.double(), diag=system.diag.double(),
                              ridge=system.ridge.double() if hasattr(system.ridge,'double') else system.ridge)
    step, stats = original(normal, g, precise, jac.double(), ids, scale, color_grad.double(), maxiter=216)
    event.update(recovered=True, **stats)
    print('Schur retry',event,flush=True)
    return step, stats


def enable(photo, *, precision_retry=False, shared_pose=False):
    from weakref import proxy

    obj = photo
    photo = proxy(obj)
    photo.schur_log = []
    photo.schur_retries = []
    solver = solve_coupled
    if precision_retry:
        from functools import partial
        solver = partial(high_precision_retry, solve_coupled, photo.schur_retries)

    def solve(normal, g):
        # Use the same rotation subspace for the pose-color cross block as
        # for the projected normal matrix. Translation is never solved here.
        jac = photo.ray_jacobian
        if shared_pose and len(g) == 3:
            jac = jac[..., :3].contiguous()
        step, log = solver(
            normal,
            g,
            photo.linear_system,
            jac,
            np.zeros_like(photo.ids) if shared_pose else photo.ids,
            photo.scale,
            photo.color_gradient,
        )
        photo.schur_log.append(log)
        return step

    photo.solve_coupled = solve
    return obj
