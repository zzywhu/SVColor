"""Native camera frames and timestamped EasyColor camera matrices."""
import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp
from src.dataloader.reader_easycolor import manifest_image, match_camera_timestamps


def split_frame_indices(frame_count, test_every):
    if test_every < 0 or test_every == 1:
        raise ValueError("test_every must be zero or at least two")
    frames = np.arange(frame_count)
    heldout = (
        frames % test_every == 0 if test_every else np.zeros(frame_count, dtype=bool)
    )
    train_ids, test_ids = frames[~heldout], frames[heldout]
    if len(train_ids) < 2:
        raise ValueError("At least two training cameras are required")
    return train_ids, test_ids


def pose_and_coloring_indices(frame_count, test_every=8):
    """All frames optimize poses; evaluation RGB is excluded only from coloring."""
    color, evaluation = split_frame_indices(frame_count, test_every)
    return np.arange(frame_count), color, evaluation


def interpolate_heldout_poses(initial, refined, timestamps, train_ids, test_ids):
    """Transfer training-camera rotation and center corrections using timestamps only."""
    timestamps = np.asarray(timestamps)
    train = np.asarray(train_ids)
    test = np.asarray(test_ids)
    if (len(train) < 2 or np.intersect1d(train, test).size or
            not np.all(np.diff(timestamps) > 0) or not np.all(np.diff(train) > 0)):
        raise ValueError("Expected disjoint frame indices and ordered timestamps and training frames")
    initial_train = np.linalg.inv(initial[train])
    refined_train = np.linalg.inv(refined[train])
    initial_test = np.linalg.inv(initial[test])
    correction = Rotation.from_matrix(
        refined_train[:, :3, :3] @ initial_train[:, :3, :3].transpose(0, 2, 1)
    )
    source = timestamps[train] - timestamps[train[0]]
    queries = (timestamps[test] - timestamps[train[0]]).clip(source[0], source[-1])
    centre_offsets = refined_train[:, :3, 3] - initial_train[:, :3, 3]
    initial_test[:, :3, :3] = Slerp(source, correction)(queries).as_matrix() @ initial_test[:, :3, :3]
    initial_test[:, :3, 3] += np.column_stack([
        np.interp(queries, source, centre_offsets[:, axis]) for axis in range(3)
    ])
    return np.linalg.inv(initial_test)


def camera_table(path, frames):
    table = np.loadtxt(path, ndmin=2)
    if table.shape[1] != 14 or not len(table) or not np.isfinite(table).all():
        raise ValueError(f"Invalid EasyColor matrix trajectory {path}")
    table = table[np.argsort(table[:, 1])]
    _, index = match_camera_timestamps([f["timestamp"] for f in frames], table[:, 1])
    order = table[index]
    poses = np.broadcast_to(np.eye(4), (len(order), 4, 4)).copy()
    rotation = order[:, 2:11].reshape(-1, 3, 3)
    if abs(np.linalg.det(rotation) - 1.0).max() > 1e-4:
        raise ValueError("Invalid PnP rotations")
    poses[:, :3, :3] = Rotation.from_matrix(rotation).as_matrix()
    poses[:, :3, 3] = order[:, 11:14]
    return poses


def write_camera_table(path, frames):
    poses = np.asarray([frame["w2c"] for frame in frames])
    table = np.column_stack(
        (
            np.arange(len(poses)),
            [frame["timestamp"] for frame in frames],
            poses[:, :3, :3].reshape(-1, 9),
            poses[:, :3, 3],
        )
    )
    np.savetxt(
        path,
        table,
        fmt=["%d", "%.6f"] + ["%.10f"] * 12,
        header="idx timestamp r00 r01 r02 r10 r11 r12 r20 r21 r22 tx ty tz",
    )


class CameraImages:
    def __init__(self, manifest, device):
        self.k = np.asarray(manifest["intrinsics"])
        self.width, self.height = manifest["image_size"]
        self.images = np.empty(
            (len(manifest["frames"]), self.height, self.width, 3), np.uint8
        )
        for i in range(len(manifest["frames"])):
            self.images[i] = manifest_image(manifest, i)[..., ::-1]
        self.device = device

    def sample(self, ids, count, rng):
        pixels = rng.integers((0, 0), (self.width, self.height), (len(ids), count, 2))
        rgb = self.images[ids[:, None], pixels[..., 1], pixels[..., 0]]
        return pixels, torch.as_tensor(rgb, device=self.device).float() / 255.0


def initial_camera_file(source, calibration_path, requested, run_dir, *, exposure_times=None):
    """Compose default seeds from timestamps and calibration, ignoring database init poses.

    Explicit pose overrides remain available to unrelated visualization/refinement
    callers. The formal SVBA and comparison preparation paths always pass None.
    """
    from pathlib import Path
    import yaml
    from src.dataloader.reader_easycolor import (
        calibration_parameters, raw_image_dir, read_trajectory, timestamp_files,
    )

    source = Path(source)
    if requested is not None:
        path = Path(requested).resolve()
        if not path.is_file():raise FileNotFoundError(path)
        return path
    calibration = yaml.safe_load(Path(calibration_path).read_text())
    images = timestamp_files(raw_image_dir(source), {".png", ".jpg", ".jpeg"})
    times, world_from_imu = read_trajectory(source / "lidar_poses.txt")
    from src.rig_initialization import ENDPOINT_TOLERANCE_SECONDS, INITIALIZATION_PROTOCOL
    images = [(t,p) for t,p in images if times[0]-ENDPOINT_TOLERANCE_SECONDS <= t <= times[-1]+ENDPOINT_TOLERANCE_SECONDS]
    if not images:raise ValueError('No images overlap the supplied LiDAR trajectory')
    if exposure_times is not None:
        _, ids = match_camera_timestamps(exposure_times, [t for t,_ in images])
        images = [images[i] for i in ids]
    _, _, camera_from_imu = calibration_parameters(calibration)
    from src.rig_initialization import camera_poses_from_lidar
    poses = camera_poses_from_lidar(times, world_from_imu, [t for t,_ in images], camera_from_imu)
    output = Path(run_dir) / "pose_init_from_lidar.txt"
    output.parent.mkdir(parents=True,exist_ok=True)
    write_camera_table(output, [dict(timestamp=t, w2c=p) for (t,_),p in zip(images,poses)])
    import hashlib, json
    stamps = np.asarray([t for t,_ in images])
    (output.parent/'pose_initialization.json').write_text(json.dumps(dict(
        protocol=INITIALIZATION_PROTOCOL, source='LiDAR timestamps and dataset calibration; no database init pose',
        trajectory_sha256=hashlib.sha256((source/'lidar_poses.txt').read_bytes()).hexdigest(),
        calibration_sha256=hashlib.sha256(Path(calibration_path).read_bytes()).hexdigest(),
        interpolation='SO(3) SLERP and linear world-space translation',
        endpoint_tolerance_seconds=ENDPOINT_TOLERANCE_SECONDS,
        endpoint_held_indices=np.flatnonzero((stamps<times[0])|(stamps>times[-1])).tolist(),
        exposure_times=stamps.tolist()),indent=2)+'\n')
    return output
