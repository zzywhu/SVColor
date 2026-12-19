"""Shared mounting and per-frame exposure errors used at initialization."""
import json
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from src.dataloader.reader_easycolor import read_trajectory

DRIFT_SEED = 3721
MOUNT_JITTER = "shared-mount-uniform-exposure-v1"
OPTICAL_MOUNT_JITTER = "shared-mount-camera-axis-v2"
MOUNT_AXIS_TILT_DEG = 10.0
MOUNT_TRANSLATION_CM_PER_SCALE = 10.0
MOUNT_ROTATION_DEG_PER_SCALE = 1.0
TIME_JITTER_MS_PER_SCALE = 10.0


def camera_noise_plan(scale, time_jitter_ms=None, *, legacy_axis=False):
    """Scale the shared mounting error and per-image exposure jitter together."""
    jitter = TIME_JITTER_MS_PER_SCALE * scale if time_jitter_ms is None else time_jitter_ms
    if not np.isfinite([scale, jitter]).all() or min(scale, jitter) < 0:
        raise ValueError("Scale and time jitter must be finite and nonnegative")
    plan = dict(
        perturbation_model=MOUNT_JITTER,
        time_jitter_ms=jitter,
        mount_translation_cm=MOUNT_TRANSLATION_CM_PER_SCALE * scale,
        mount_rotation_deg=MOUNT_ROTATION_DEG_PER_SCALE * scale,
        noise_seed=DRIFT_SEED,
    )
    if not legacy_axis:
        plan.update(perturbation_model=OPTICAL_MOUNT_JITTER, rotation_axis_tilt_deg=MOUNT_AXIS_TILT_DEG)
    return plan


def perturbed_camera_mount(nominal, plan):
    """Apply one common C2B error, preserving the original body translation draw."""
    mount = nominal.copy()
    directions = np.random.default_rng([plan["noise_seed"], 5, 1729]).normal(size=(2, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    angle = np.deg2rad(plan["mount_rotation_deg"])
    if plan["perturbation_model"] == OPTICAL_MOUNT_JITTER:
        tilt = np.deg2rad(plan["rotation_axis_tilt_deg"])
        azimuth = np.arctan2(directions[0, 1], directions[0, 0])
        axis = np.array([np.sin(tilt) * np.cos(azimuth), np.sin(tilt) * np.sin(azimuth), np.cos(tilt)])
        # Right multiplication expresses the axis in the nominal camera frame.
        mount[:3, :3] = nominal[:3, :3] @ Rotation.from_rotvec(angle * axis).as_matrix()
    elif plan["perturbation_model"] == MOUNT_JITTER:
        axis = nominal[:3, :3].T @ directions[0]
        mount[:3, :3] = Rotation.from_rotvec(angle * directions[0]).as_matrix() @ nominal[:3, :3]
    else:
        raise ValueError("Unknown shared mount protocol")
    shift = 0.01 * plan["mount_translation_cm"] * directions[1]
    mount[:3, 3] += shift
    return mount, axis, shift


def jitter_exposures(stamps, bounds, jitter_ms, seed):
    """Use one random realization across 0–250 ms, rejecting inversions at the largest scale."""
    stamps = np.asarray(stamps, dtype=np.float64)
    if (
        stamps.ndim != 1
        or not len(stamps)
        or not np.isfinite(stamps).all()
        or np.any(np.diff(stamps) <= 0)
    ):
        raise ValueError("Expected ordered image timestamps")
    if not np.isfinite(jitter_ms) or jitter_ms < 0:
        raise ValueError("Expected finite nonnegative time jitter")
    if jitter_ms == 0:
        return stamps.copy(), 0
    # Keep the historical sampling horizon so only the amplitude changes for a fixed seed.
    horizon = max(250.0, jitter_ms) * 0.001
    rng = np.random.default_rng([seed, _timestamp_key(stamps[0]), 913])
    lo, hi = bounds
    # Preserve the existing endpoint hold for images already beyond the LiDAR interval.
    low = np.clip((lo - stamps) / horizon, -1.0, 0.0)
    high = np.clip((hi - stamps) / horizon, 0.0, 1.0)
    unit = rng.uniform(low, high)
    rejected = 0
    for _ in range(64):
        collisions = np.flatnonzero(np.diff(stamps + unit * horizon) <= 0)
        if not len(collisions):
            return stamps + unit * (jitter_ms * 0.001), rejected
        ids = np.union1d(collisions, collisions + 1)
        rejected += len(ids)
        unit[ids] = rng.uniform(low[ids], high[ids])
    # Dense captures can have many overlapping windows. Sample inside the feasible
    # interval given the two neighbors instead of repeatedly rejecting entire pairs.
    ordered = stamps.copy()
    for _ in range(16):
        for start in (0, 1):
            ids = np.arange(start, len(stamps), 2)
            left = np.r_[-np.inf, ordered[:-1]][ids]
            right = np.r_[ordered[1:], np.inf][ids]
            a = np.maximum(stamps[ids] + low[ids] * horizon, np.nextafter(left, np.inf))
            b = np.minimum(stamps[ids] + high[ids] * horizon, np.nextafter(right, -np.inf))
            ordered[ids] = rng.uniform(a, b)
    return stamps + (ordered - stamps) * (jitter_ms * 0.001 / horizon), rejected + len(stamps)


def write_mount_jitter_input(source, table, lidar_file, calibration, plan):
    """Keep image identifiers unchanged. Use the perturbed clock only for pose initialization."""
    from src.dataloader.reader_easycolor import calibration_parameters
    from src.rig_initialization import camera_poses_from_lidar

    times, body = read_trajectory(lidar_file)
    rows = np.loadtxt(source, ndmin=2)
    stamps = np.asarray(
        json.loads((source.parent / "pose_initialization.json").read_text())["exposure_times"]
    )
    np.testing.assert_allclose(stamps, rows[:, 1], atol=1.0e-6, rtol=0)
    seed = plan["noise_seed"]
    query, rejected = jitter_exposures(stamps, times[[0, -1]], plan["time_jitter_ms"], seed)
    nominal = np.linalg.inv(calibration_parameters(yaml.safe_load(calibration.read_text()))[2])
    mount, axis, shift = perturbed_camera_mount(nominal, plan)
    poses = camera_poses_from_lidar(times, body, query, np.linalg.inv(mount))
    rows[:, 2:11] = poses[:, :3, :3].reshape(-1, 9)
    rows[:, 11:14] = poses[:, :3, 3]
    np.savetxt(table, rows, fmt=["%d"] + ["%.17g"] * 13)
    np.save(table.parent / "exposure_times.npy", query)
    offsets = (query - stamps) * 1e3
    report = dict(
        plan,
        rotation_axis_camera=axis.tolist(),
        translation_delta_body_m=shift.tolist(),
        offsets_ms=offsets.tolist(),
        rejected_samples=rejected,
        jitter_rms_ms=float(np.sqrt(np.mean(offsets**2))),
        endpoint_held_indices=np.flatnonzero((query < times[0]) | (query > times[-1])).tolist(),
    )
    (table.parent / "perturbation.json").write_text(json.dumps(report, indent=2) + "\n")


def _timestamp_key(t):
    return round(float(t) * 1_000_000) % (1 << 64)
