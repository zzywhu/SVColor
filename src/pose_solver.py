"""Damped least squares for per-camera poses on a frozen voxel field."""
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import lsmr


def left_increment(pose, step):
    """Apply a local camera-frame increment (rotation in radians, translation in metres)."""
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_rotvec(step[:3]).as_matrix()
    transform[:3, 3] = step[3:]
    return transform @ pose


def solve_pose_system(
    poses,
    pose_reference,
    patch_photo,
    rendered_photo,
    steps,
    pose_rotation_sigma=0.09,
    pose_position_sigma=0.35,
    *,
    movable_cameras=None,
    parameterization=None,
    relative_prior=None,
    validation=None,
):
    cameras = len(poses)
    columns = cameras * 6
    movable = np.arange(cameras) if movable_cameras is None else np.asarray(movable_cameras, dtype=int)
    if (not len(movable) or (movable < 0).any() or (movable >= cameras).any() or
            len(np.unique(movable)) != len(movable)):
        raise ValueError('Expected distinct movable camera indices within the pose table')
    active = (6 * movable[:, None] + np.arange(6)).ravel()
    if parameterization is not None and movable_cameras is not None:
        raise ValueError('Factorized solve currently requires all camera variables; use camera-space localization for heldout queries')
    if validation is not None and parameterization is not None and hasattr(parameterization,'retract_parameters'):
        raise ValueError('Per-camera rollback requires free SE3 variables, not a time-only manifold')
    reference_centres = np.linalg.inv(pose_reference)[:, :3, 3]

    def pose_residual(p):
        rotation = Rotation.from_matrix(
            p[:, :3, :3] @ pose_reference[:, :3, :3].transpose(0, 2, 1)
        ).as_rotvec()
        centre = np.linalg.inv(p)[:, :3, 3]
        return np.column_stack(
            (
                rotation / pose_rotation_sigma,
                (centre - reference_centres) / pose_position_sigma,
            )
        )

    def loss_at(p):
        total = np.sum(pose_residual(p) ** 2)
        for term in (rendered_photo, patch_photo, relative_prior):
            if term is not None:
                errors = term.evaluate(p, jacobian=False)[0]
                normalizer = np.asarray(getattr(term,'normalization_scale',1.))
                total += np.sum(8 * (np.sqrt(1 + (errors / 2) ** 2) - 1)*normalizer**2)
        return total

    loss = loss_at(poses)
    validation_reference = validation.statistics(poses) if validation is not None else None
    damping = 0.001
    history = []
    for step in range(steps):
        rows, cols, vals, r = [], [], [], []
        pose_jacobian = np.zeros((cameras, 6, 6))
        pose_jacobian[:, :3, :3] = np.eye(3) / pose_rotation_sigma
        pose_jacobian[:, 3:, 3:] = (
            -poses[:, :3, :3].transpose(0, 2, 1) / pose_position_sigma
        )
        pose_rows = np.arange(6 * cameras).reshape(cameras, 6, 1)
        rows.append(np.broadcast_to(pose_rows, pose_jacobian.shape).ravel())
        pose_cols = np.arange(6 * cameras).reshape(cameras, 1, 6)
        cols.append(np.broadcast_to(pose_cols, pose_jacobian.shape).ravel())
        vals.append(pose_jacobian.ravel())
        r.append(pose_residual(poses).ravel())
        total_rows = 6 * cameras
        if rendered_photo is not None:
            error, photo_jac, photo_camera = rendered_photo.evaluate(
                poses, jacobian=True
            )
            weight = (1 + (error / 2) ** 2) ** (-0.25)
            weight *= getattr(rendered_photo,'normalization_scale',1.)
            rows.append(np.repeat(total_rows + np.arange(len(error)), 6))
            cols.append((photo_camera[:, None] * 6 + np.arange(6)).ravel())
            vals.append((photo_jac * weight[:, None]).ravel())
            r.append(error * weight)
            total_rows += len(error)
        error, jac, pair_cols = patch_photo.evaluate(poses, jacobian=True)
        weight = (1 + (error / 2) ** 2) ** (-0.25)
        weight *= getattr(patch_photo,'normalization_scale',1.)
        rows.append(np.repeat(total_rows + np.arange(len(error)), 12))
        cols.append(pair_cols.ravel())
        vals.append((jac * weight[:, None]).ravel())
        r.append(error * weight)
        total_rows += len(error)
        if relative_prior is not None:
            error, jac, pair_cols = relative_prior.evaluate(poses,jacobian=True)
            weight = (1+(error/2)**2)**(-.25)
            rows.append(np.repeat(total_rows+np.arange(len(error)),12))
            cols.append(pair_cols.ravel())
            vals.append((jac*weight[:,None]).ravel())
            r.append(error*weight)
            total_rows += len(error)
        A = coo_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
            shape=(total_rows, columns),
        ).tocsr()
        if movable_cameras is not None:
            A = A[:, active]
        mapping = parameterization.tangent_map(poses) if parameterization is not None else None
        solve_A = (A@mapping).tocsr() if mapping is not None else A
        scale = np.sqrt(np.asarray(solve_A.power(2).sum(0)).ravel()).clip(1e-6)
        scaled = solve_A.multiply(1 / scale).tocsr()
        weighted_residual = np.concatenate(r)
        update = (
            lsmr(
                scaled,
                -weighted_residual,
                damp=damping,
                atol=1e-5,
                btol=1e-5,
                maxiter=120,
            )[0]
            / scale
        )
        latent = parameterization is not None and hasattr(parameterization, 'retract_parameters')
        if latent:
            update = parameterization.limit_update(update)
        dp = np.zeros((cameras, 6))
        dp[movable] = (mapping@update).reshape(-1,6) if mapping is not None else update.reshape(-1,6)
        scale = np.maximum(
            1.0,
            np.maximum(
                np.linalg.norm(dp[:, :3], axis=1) / np.deg2rad(0.5),
                np.linalg.norm(dp[:, 3:], axis=1) / 0.08,
            ),
        )
        if latent:
            # A rectangular time model cannot independently clip camera steps:
            # that would leave its manifold. Scale the entire latent update.
            update /= scale.max()
        else:
            bounded = dp / scale[:, None]
            dp = (
                bounded
                if weighted_residual @ (A @ bounded.ravel()[active]) < 0
                else dp / scale.max()
            )
        accepted = False
        rolled_back = set()
        accepted_guard = None
        for fraction in (1.0, 0.5, 0.25, 0.125):
            if latent:
                candidate, trial = parameterization.retract_parameters(update*fraction)
            elif parameterization is not None:
                candidate=parameterization.retract(poses,dp*fraction)
            else:
                candidate = poses.copy()
                for i in movable:
                    candidate[i] = left_increment(poses[i], dp[i] * fraction)
            if validation is not None:
                candidate, guard = validation.filter_candidate(poses,candidate,movable,validation_reference)
                rolled_back.update(guard['rolled_back'])
            new_loss = loss_at(candidate)
            if new_loss < loss:
                if latent:
                    parameterization.accept(trial)
                poses, loss = candidate, new_loss
                damping = max(1e-5, damping / 2)
                accepted = True
                if validation is not None:accepted_guard=guard
                break
        if not accepted:
            damping *= 10
        entry = dict(step=step + 1, loss=float(loss), accepted=accepted)
        if validation is not None:
            entry.update(validation_rolled_back_trials=sorted(rolled_back),
                validation_accepted=accepted_guard,
                validation_supported_cameras=int(validation.supported.sum()))
        history.append(entry)
    return poses, history
