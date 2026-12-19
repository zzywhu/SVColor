"""Timestamped camera initialization and diagnostic extrinsic fitting."""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

INITIALIZATION_PROTOCOL = "timestamp-lidar-calibration-all-frames-v4"
ENDPOINT_TOLERANCE_SECONDS = 1.1


def trajectory_file(path, times, poses):
    """Write timestamped body-to-world poses without importing the CUDA renderer."""
    quaternions = Rotation.from_matrix(poses[:, :3, :3]).as_quat()
    np.savetxt(path, np.c_[times, poses[:, :3, 3], quaternions], fmt="%.12f")


def interpolate_body_poses(times, world_body, image_times):
    times = np.asarray(times, dtype=np.float64)
    poses = np.asarray(world_body, dtype=np.float64)
    query = np.asarray(image_times, dtype=np.float64)
    if (
        times.ndim != 1
        or not len(times)
        or poses.shape != (len(times), 4, 4)
        or query.ndim != 1
        or not np.isfinite(times).all()
        or not np.isfinite(query).all()
        or not np.isfinite(poses).all()
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError("Expected finite ordered body poses and exposure timestamps")
    if np.any(query < times[0] - ENDPOINT_TOLERANCE_SECONDS) or np.any(
        query > times[-1] + ENDPOINT_TOLERANCE_SECONDS
    ):
        raise ValueError(
            "Camera exposure outside the LiDAR trajectory; select the common time interval"
        )
    local = times - times[0]
    q = np.clip(query - times[0], 0.0, local[-1])
    result = np.broadcast_to(np.eye(4), (len(query), 4, 4)).copy()
    result[:, :3, :3] = (
        Slerp(local, Rotation.from_matrix(poses[:, :3, :3]))(q).as_matrix()
        if len(times) > 1
        else poses[0, :3, :3]
    )
    result[:, :3, 3] = np.column_stack([np.interp(q, local, axis) for axis in poses[:, :3, 3].T])
    return result


def camera_poses_from_lidar(times, world_body, image_times, camera_from_body):
    """Return W2C = dataset C2B inverse times interpolated body-to-world inverse."""
    return np.asarray(camera_from_body) @ np.linalg.inv(
        interpolate_body_poses(times, world_body, image_times)
    )


def fit_shared_camera_to_body(times, world_body, image_times, noisy_w2c, train_ids):
    """Project the selected optimization cameras onto one rig: SO(3) and centre LS.

    This is input preparation only; no image pixels enter it. The all-frame
    protocol passes every camera index, including coloring-evaluation frames.
    Equal per-frame weights minimize rotation Frobenius and camera-centre errors
    independently after expressing each observation in its exposure-time body.
    """
    train = np.asarray(train_ids, dtype=int)
    query = np.asarray(image_times)
    camera = np.asarray(noisy_w2c, dtype=np.float64)
    if (
        train.ndim != 1
        or not len(train)
        or len(np.unique(train)) != len(train)
        or np.any(train < 0)
        or np.any(train >= len(query))
        or camera.shape != (len(query), 4, 4)
        or not np.isfinite(camera[train]).all()
    ):
        raise ValueError("Expected unique training indices and finite timestamped W2C cameras")
    body = interpolate_body_poses(times, world_body, query[train])
    relative = np.linalg.inv(body) @ np.linalg.inv(camera[train])
    u, _, vt = np.linalg.svd(relative[:, :3, :3].mean(axis=0))
    correction = np.eye(3)
    correction[2, 2] = np.linalg.det(u @ vt)
    mount = np.eye(4)
    mount[:3, :3] = u @ correction @ vt
    mount[:3, 3] = relative[:, :3, 3].mean(axis=0)
    translation = np.linalg.norm(relative[:, :3, 3] - mount[:3, 3], axis=1)
    angles = np.rad2deg(Rotation.from_matrix(relative[:, :3, :3] @ mount[:3, :3].T).magnitude())
    return mount, dict(
        fitted_camera_indices=train.tolist(),
        image_pixels_used=False,
        endpoint_held_training_indices=train[
            (query[train] < np.asarray(times)[0]) | (query[train] > np.asarray(times)[-1])
        ].tolist(),
        translation_rmse_m=float(np.sqrt(np.mean(translation**2))),
        rotation_rmse_deg=float(np.sqrt(np.mean(angles**2))),
        objective="Uniform camera-centre LS and chordal SO(3) projection in exposure-time body coordinates",
    )
