"""Camera-frame GN steps with optional scene-specific MLP preconditioning.

The MLP transports increments across views. The independent term has full
rank, even at the coarsest band. No body, exposure, or mount enters the solve.
"""
import numpy as np
import torch
from torch import nn

from src.soft_rig_ba import se_exp


def features(seed):
    camera = np.linalg.inv(seed)
    center = camera[:, :3, 3].copy()
    center -= center.mean(0)
    center /= max(np.linalg.norm(center, axis=1).mean(), 1.0e-6)
    return np.column_stack((camera[:, :3, :3].reshape(-1, 9), center))


class PoseMLP(nn.Module):
    def __init__(self, width=32, variation=1.0):
        super().__init__()
        self.variation = variation
        self.layers = nn.ModuleList(
            [nn.Linear(12, width)] + [nn.Linear(width, width) for _ in range(4)]
        )
        self.head = nn.Linear(width, 6)
        for m in self.layers:
            nn.init.kaiming_normal_(m.weight)
            nn.init.zeros_(m.bias)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        h0 = self.layers[0](x).relu()
        h = self.layers[1](h0).relu()
        h = (self.layers[2](h) + h0).relu()
        h = self.layers[3](h).relu()
        h = self.layers[4](h).relu()
        return self.head(h * (self.variation / h.shape[-1] ** 0.5))


class CameraStep:
    def __init__(self, seed, *, neural, device="cuda", width=32, seed_id=3721, variation=1.0):
        self.device = device
        self.x = torch.as_tensor(features(seed), device=device, dtype=torch.float32)
        self.net = None
        if neural:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(seed_id)
                self.net = PoseMLP(width, variation).to(device)

    def jacobian(self, d):
        from torch.func import functional_call, jacrev, vmap

        def apply(params, x):
            return functional_call(self.net, params, (x,))[:d]

        out = vmap(jacrev(apply), in_dims=(None, 0))(dict(self.net.named_parameters()), self.x)
        return torch.cat([x.flatten(2) for x in out.values()], dim=2).flatten(0, 1)

    def advance(self, poses, h, g, level, angular, linear, *, units, trust=0.02):
        """Eliminate parameter increments using a damped dual GN system.

        In normalized pose coordinates v = (J/sqrt(n)) dtheta + diag(b) de,
        the least parameter energy ||dtheta||^2 + ||de||^2 is
        v.T (JJ.T/n + diag(b^2))^-1 v. angular and linear supply b^2.
        """
        n = len(poses)
        d = 3 if level == 4 else 6
        idx = (np.arange(n)[:, None] * 6 + np.arange(d)).ravel()
        H = torch.as_tensor(h[idx, :][:, idx].toarray(), device=self.device, dtype=torch.float64)
        G = H.new_tensor(g[idx])
        scale = H.new_tensor(units[:d]).repeat(n)
        H *= scale[:, None] * scale[None]
        G *= scale
        diagonal = H.diagonal().clone().clamp_min(1.0e-8)
        H.diagonal().add_(trust * diagonal)
        neural = self.net is not None and angular is not None
        if neural:
            J = self.jacobian(d)
            # Normalize a common shift of all cameras to a unit eigenvalue.
            K = (J @ J.T).double() / n
            b2 = H.new_tensor(([angular] * 3 + [linear] * 3)[:d]).repeat(n)
            if (b2 <= 0).any():
                raise ValueError("Independent camera updates must stay enabled")
            K.diagonal().add_(b2)
            precision = torch.cholesky_inverse(torch.linalg.cholesky(K))
            lm = diagonal.reshape(n, d).mean(0).sqrt().repeat(n) * (0.01**0.5)
            H += lm[:, None] * precision * lm[None]
        v = torch.cholesky_solve(-G[:, None], torch.linalg.cholesky(H)).flatten()
        if neural:
            # Recover the MLP and independent steps in the dual system.
            # Re-evaluate the nonlinear network after the parameter update.
            with torch.no_grad():
                U = lm / lm.mean()
                dual = precision @ (v * U)
                dw = J.T @ (dual / n).float()
                before = self.net(self.x)[:, :d]
                for param, step in zip(
                    self.net.parameters(), dw.split([p.numel() for p in self.net.parameters()])
                ):
                    param.add_(step.reshape_as(param))
                change = (self.net(self.x)[:, :d] - before).flatten().double()
                v = (change + b2 * dual) / U
        raw = (v * scale).reshape(n, d).cpu().numpy()
        if not np.isfinite(raw).all():
            raise FloatingPointError("Invalid pose update")
        return raw

    @torch.no_grad()
    def apply(self, poses, raw, level, edge, depth):
        # Limit trust using the projected voxel width. Local increments of
        # isolated views cannot set the learning rate of the entire sequence.
        if raw.shape != (len(poses), 3 if level == 4 else 6) or min(edge, depth) <= 0:
            raise ValueError("Invalid visual pyramid update or spatial scale")
        dx = np.zeros((len(poses), 6))
        dx[:, : raw.shape[1]] = raw
        turn = np.linalg.norm(dx[:, :3], axis=1)
        shift = np.linalg.norm(dx[:, 3:], axis=1)
        scale = 1 / np.maximum(1.0, np.maximum(turn / (0.5 * edge / depth), shift / (0.25 * edge)))
        dx *= scale[:, None]
        return se_exp(dx) @ poses, dict(
            step_deg=float(np.degrees(np.mean(turn * scale))),
            step_m=float(np.mean(shift * scale)),
            step_scatter=dx.std(0).tolist(),
            clipped=int(np.sum(scale < 1)),
        )
