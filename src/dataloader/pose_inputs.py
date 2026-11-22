"""Native camera frames and timestamped EasyColor camera matrices."""
import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp
from src.dataloader.reader_easycolor import associate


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
    if table.shape != (len(frames), 14) or not np.isfinite(table).all():
        raise ValueError(f"Invalid EasyColor matrix trajectory {path}")
    table = table[np.argsort(table[:, 1])]
    index, _, _ = associate([f["timestamp"] for f in frames], table[:, 1], 2e-6)
    if len(np.unique(index)) != len(frames):
        raise ValueError("PnP timestamps must match images one-to-one")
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
        for i, frame in enumerate(manifest["frames"]):
            bgr = cv2.imread(frame["image"], cv2.IMREAD_COLOR)
            if bgr is None or bgr.shape[:2] != (self.height, self.width):
                raise ValueError(
                    f"Missing or unexpected native image shape: {frame['image']}"
                )
            self.images[i] = bgr[..., ::-1]
        self.device = device

    def sample(self, ids, count, rng):
        pixels = rng.integers((0, 0), (self.width, self.height), (len(ids), count, 2))
        rgb = self.images[ids[:, None], pixels[..., 1], pixels[..., 0]]
        return pixels, torch.as_tensor(rgb, device=self.device).float() / 255.0
