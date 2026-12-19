"""Camera-only Levenberg-Marquardt steps for SH0 and multi-view ray observations."""
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, diags
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation
from src.exposure_knots import left_jacobian


def se_exp(x):
    x = np.atleast_2d(x)
    t = np.tile(np.eye(4), (len(x), 1, 1))
    t[:, :3, :3] = Rotation.from_rotvec(x[:, :3]).as_matrix()
    t[:, :3, 3] = (left_jacobian(x[:, :3]) @ x[:, 3:, None])[:, :, 0]
    return t


def se_log(t):
    r = Rotation.from_matrix(t[:, :3, :3]).as_rotvec()
    return np.column_stack((r, np.linalg.solve(left_jacobian(r), t[:, :3, 3, None])[:, :, 0]))


@dataclass
class State:
    camera: np.ndarray  # world to camera
    mount: np.ndarray | None  # camera to body, absent for pure visual BA
    lidar: np.ndarray  # scan to world
    displacement: np.ndarray
    time_correction_s: np.ndarray | None = None


def photo_equations(factors, poses, derivatives):
    cost = 0.0
    h = csr_matrix((poses.shape[0] * 6,) * 2)
    g = np.zeros(h.shape[0])
    for f in factors:
        if hasattr(f, "reduced_equations"):
            value, hf, gf = f.reduced_equations(poses, derivatives)
            cost += value
            if derivatives:
                h += hf
                g += gf
            continue
        r, j, idx = f.evaluate(poses, jacobian=derivatives)
        scale = np.asarray(getattr(f, "normalization_scale", 1.0))
        root = np.hypot(1, r / 2)
        cost += np.sum(4 * (root - 1) * scale**2)
        if derivatives:
            cols = idx[:, None] * 6 + np.arange(6) if idx.ndim == 1 else idx
            rows = np.broadcast_to(np.arange(len(r))[:, None], cols.shape)
            mat = coo_matrix(
                (j.ravel(), (rows.ravel(), cols.ravel())), shape=(len(r), h.shape[0])
            ).tocsr()
            w = scale**2 / root
            h += mat.T @ mat.multiply(np.broadcast_to(w, r.shape)[:, None])
            g += mat.T @ (w * r)
    return cost, h, g


def optimize(scene, initial, factors, steps=4):
    state = initial
    if state.mount is not None:
        raise ValueError("Visual BA expects independent camera poses")
    history = []
    damping = 0.01
    scene.camera_steps = []
    for _ in range(steps):
        loss, h, g = photo_equations(factors, state.camera, True)
        normal = (h + diags(damping * np.maximum(h.diagonal(), 1e-8))).tocsc()
        # Pose-only rows are already in normal and g, with no extra SH0 blocks.
        if hasattr(factors[0], "solve_coupled") and all(
            getattr(f, "pose_only", False) for f in factors[1:]
        ):
            from src.dc_schur import SchurConvergenceError

            try:
                dx = factors[0].solve_coupled(normal, g)
            except SchurConvergenceError as error:
                print(f"[SVBA] Rejecting LM step: {error}; increasing damping", flush=True)
                scene.camera_steps.append(dict(fraction=0.0, solve_failed=True))
                history.append(False)
                damping *= 10
                continue
        elif getattr(factors[0], "dense_camera_solve", False) and normal.shape[0] <= 3200:
            from scipy.linalg import solve

            dx = solve(normal.toarray(), -g, assume_a="pos")
        else:
            dx = spsolve(normal, -g)
        dx = dx.reshape(-1, 6)
        accepted = False
        if not np.isfinite(dx).all():
            raise FloatingPointError("Nonfinite camera step")
        if dx.shape != (len(state.camera), 6):
            raise ValueError("Expected one SE(3) step per camera")
        for fraction in (1.0, 0.5, 0.25):
            candidate = State(se_exp(dx * fraction) @ state.camera, None, state.lidar, None)
            new = photo_equations(factors, candidate.camera, False)[0]
            if np.isfinite(new) and new < loss:
                state = candidate
                accepted = True
                break
        scene.camera_steps.append(
            dict(
                fraction=fraction if accepted else 0.0,
                raw_max_deg=float(np.rad2deg(np.linalg.norm(dx[:, :3], axis=1).max())),
                raw_max_cm=float(100 * np.linalg.norm(dx[:, 3:], axis=1).max()),
            )
        )
        history.append(accepted)
        damping = damping / 2 if accepted else damping * 10
    return state, history
