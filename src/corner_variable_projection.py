"""Variable projection of shared corner DC radiance on frozen density rays."""
import numpy as np
import torch
from scipy.sparse import block_diag

CG_STATIONARITY_LIMIT = 0.002


def pose_ray_jacobian(rotations, direction, origin_grad, direction_grad):
    """Chain world ray derivatives to a left increment of world-to-camera [rotation, translation]."""
    local_ray = (rotations @ direction.detach().unsqueeze(2)).squeeze(2)
    local_ray_grad = (rotations @ direction_grad.unsqueeze(2)).squeeze(2)
    translation = -(rotations @ origin_grad.unsqueeze(2)).squeeze(2)
    return torch.cat((-torch.linalg.cross(local_ray, local_ray_grad), translation), dim=1)


class CornerSystem:
    """Store sparse A and its transpose; unknowns are RGB minus gray (SH0 times Y00)."""

    def __init__(self, rows, keys, coef, n, ridge):
        self.ridge = ridge
        unique, idx = torch.unique(keys, return_inverse=True)
        self.keys = unique
        m = len(unique)

        def sparse(i, j, values, shape):
            # Coalesce repeated corners along the same ray before forming the diagonal.
            return torch.sparse_coo_tensor(
                torch.stack([i, j]), values, shape
            ).coalesce()

        a = sparse(rows, idx.reshape(-1), coef, (n, m))
        self.diag = coef.new_full((m,), ridge).index_add_(
            0, a.indices()[1], a.values() ** 2
        )
        self.a = a.to_sparse_csr()
        self.at = a.t().coalesce().to_sparse_csr()

    def fit(self, y):
        rhs = self.at @ y
        x = torch.zeros_like(rhs)
        r = rhs.clone()
        p = r / self.diag[:, None]
        rz = (r * p).sum(0)
        # Keep the original 80-step result when it passes. Large initial pose
        # errors can give poorly conditioned coarse color systems, so allow
        # extra PCG steps only if the true normal residual still fails.
        for i in range(320):
            hp = self.at @ (self.a @ p) + self.ridge * p
            alpha = rz / (hp * p).sum(0).clamp_min(1.0e-29)
            x += alpha * p
            r -= alpha * hp
            if i % 8 == 7 and (r.square().sum() < 1.0e-10 * rhs.square().sum()).item():
                break
            if i == 79:
                normal = self.at @ (self.a @ x - y) + self.ridge * x
                if (normal.norm() <= CG_STATIONARITY_LIMIT * rhs.norm().clamp_min(1.e-12)).item():
                    break
            z = r / self.diag[:, None]
            new = (r * z).sum(0)
            p = z + p * (new / rz.clamp_min(1.0e-29))
            rz = new
        e = self.a @ x - y
        penalty = (self.ridge * x.square()).sum() if torch.is_tensor(self.ridge) else self.ridge * x.square().sum()
        loss = 0.5 * (e.square().sum() + penalty)
        rel = (self.at @ e + self.ridge * x).norm() / rhs.norm().clamp_min(1.0e-12)
        return x, e, loss, float(rel)


class CornerPhoto:
    def __init__(self, field, k, ids, pixels, targets, scale, ridge=0.03):
        self.field, self.k = field, k
        self.ids, self.pixels, self.target = ids, pixels, targets
        self.scale, self.ridge = scale, ridge
        self.prior = None
        self.cache = None
        self.max_error = 0.0
        self.nfit = 0

    def batches(self, poses, grad=False, *, leaf_ids=False, quadrature=False):
        from src.corner_ray_pose import camera_rays
        from src.corner_scene import ray_intervals

        f = self.field
        world = np.linalg.inv(poses)
        for i in range(0, len(self.ids), 8192):
            sl = slice(i, i + 8192)
            o, d = camera_rays(world[self.ids[sl]], self.pixels[sl, None], self.k)
            ints = ray_intervals(f, o, d)
            _, rows, leaves = ints
            o, d = [
                torch.as_tensor(
                    t, device=f.keys.device, dtype=f.density.dtype
                ).requires_grad_(grad)
                for t in (o, d)
            ]
            interp, w, trans = f.quadrature(o, d, ints)
            # Discard negligible optical mass without renormalizing the ray.
            use = w.sum(1) > 1.0e-6
            coef = (interp[use] * w[use, :, None]).sum(1)
            idx = leaves[use]
            if quadrature:
                yield i, sl, o, d, rows[use], idx, coef, trans, interp[use], w[use]
                continue
            yield i, sl, o, d, rows[use], idx if leaf_ids else f.keys[idx], coef, trans

    def design_entries(self, poses):
        """Flat COO entries for the per-observation SH0 design matrix."""
        rows, cols, vals = [], [], []
        for i, _, o, d, row, key, coef, _ in self.batches(poses):
            rows.append(row + i)
            cols.append(key)
            vals.append(coef)
        return torch.cat(rows).repeat_interleave(8), torch.cat(cols).flatten(), torch.cat(vals).flatten()

    @torch.no_grad()
    def fit(self, poses):
        if self.cache is not None and np.array_equal(poses, self.cache[0]):
            return self.cache[1:]
        rows, cols, vals = self.design_entries(poses)
        target = self.target - 0.5
        if getattr(self, "regularizer", None) is not None:
            # Append pose-independent rows before eliminating color. Keep
            # their cost in LM trials, but only image rows have pose Jacobians.
            keys, weights = self.regularizer
            extra = torch.arange(len(keys), device=rows.device) + len(target)
            rows = torch.cat([rows, extra.repeat_interleave(keys.shape[1])])
            cols = torch.cat([cols, keys.flatten()])
            vals = torch.cat([vals, weights.flatten()])
            target = torch.cat([target, target.new_zeros((len(keys), 3))])
        system = CornerSystem(rows, cols, vals, len(target), self.ridge)
        if hasattr(self, "history_precision"):
            extra_precision = self.history_precision[system.keys]
            system.diag += extra_precision
            system.ridge = (self.ridge + extra_precision)[:, None]
        if self.prior is not None:
            target = target - system.a @ self.prior[system.keys]
        x, e, loss, rel = system.fit(target)
        if hasattr(self, "solve_coupled"):
            self.linear_system = system
            self.color_gradient = system.at @ e + system.ridge * x
        e = e[:len(self.ids)]
        if self.prior is not None:
            x = x + self.prior[system.keys]
        if not np.isfinite(rel) or rel > CG_STATIONARITY_LIMIT:
            raise ArithmeticError(f"CG stationarity {rel}")
        self.max_error = max(self.max_error, rel)
        self.nfit += 1
        base_count = getattr(self.field, "color_count", self.field.model._geo_grid_pts.numel())
        count = getattr(self, "dc_count", base_count)
        dc = x.new_zeros((count, 3))
        if self.prior is not None:
            dc.copy_(self.prior)
        dc[system.keys] = x
        self.cache = (poses.copy(), dc, e, float(loss) * self.scale**2)
        return self.cache[1:]

    def prediction_batches(self, poses, dc, grad):

        for i, sl, o, d, rows, key, a, t in self.batches(poses, grad):
            rgb = o * 0 + d * 0 + 0.5
            rgb = rgb.index_add(0, rows, (a[:, :, None] * dc[key]).sum(1))
            if grad:
                rot = torch.as_tensor(
                    poses[self.ids[sl], :3, :3], device=o.device, dtype=o.dtype
                )
                channels = []
                for c in range(3):
                    go, gd = torch.autograd.grad(
                        rgb[:, c].sum(), (o, d), retain_graph=c != 2
                    )
                    channels.append(pose_ray_jacobian(rot, d, go, gd))
            yield rgb.detach(), torch.stack(channels, dim=1) if grad else None

    def predict(self, poses, dc, grad=False):
        values = []
        jac = []
        for rgb, j in self.prediction_batches(poses, dc, grad):
            values.append(rgb)
            if grad:
                jac.append(j)
        return torch.cat(values), torch.cat(jac) if grad else None

    def reduced_equations(self, poses, derivatives):
        dc, e, loss = self.fit(poses)
        if not derivatives:
            return loss, None, None
        # Envelope gradient at the color optimum. Use fixed-color Gauss-Newton
        # curvature only as a step metric. Every trial refits all colors.
        pred, j = self.predict(poses, dc, True)
        if hasattr(self, "solve_coupled"):
            self.ray_jacobian = j
        self.forward_error = float((pred - self.target - e).abs().max())
        return self.pose_blocks(poses, e, j, loss)

    def pose_blocks(self, poses, e, j, loss):
        """Independent six-dimensional camera blocks before any color elimination."""
        idx = torch.as_tensor(self.ids, device=j.device)
        H = j.new_zeros((len(poses), 6, 6)).index_add_(0, idx, j.transpose(1, 2) @ j)
        g = j.new_zeros((len(poses), 6)).index_add_(0, idx, (j * e[:, :, None]).sum(1))
        return (
            loss,
            block_diag(H.cpu().double().numpy(), format="csr") * self.scale**2,
            g.cpu().double().numpy().ravel() * self.scale**2,
        )
