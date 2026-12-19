"""Evaluate saved rig snapshots in Replica's original world coordinates."""
from pathlib import Path

import numpy as np

from scipy.spatial.transform import Rotation


def score(estimate, truth):
    t = np.linalg.norm(estimate[:, :3, 3] - truth[:, :3, 3], axis=1) * 100
    r = np.rad2deg(
        Rotation.from_matrix(estimate[:, :3, :3] @ truth[:, :3, :3].transpose(0, 2, 1)).magnitude()
    )
    return {
        key: dict(
            median=float(np.median(x)),
            rmse=float(np.sqrt(np.mean(x**2))),
            p90=float(np.percentile(x, 90)),
        )
        for key, x in [("cm", t), ("deg", r)]
    }


def pose_errors(output, replica):
    truth = np.loadtxt(Path(replica["source"]) / "traj.txt").reshape(-1, 4, 4)
    training = np.asarray(replica["train_frame_ids"])
    held = np.asarray(replica["heldout_frame_ids"])
    ids = np.sort(np.r_[training, held])
    train_mask = np.isin(ids, training)
    scores = {}
    with np.load(output / "stage1/rig.npz") as stage:
        first = (stage["seed"], stage.get("mount"), np.load(output / "original/poses.npy"))
        scan_ids = np.rint(stage["times"] * 30).astype(int)
        np.testing.assert_array_equal(scan_ids, replica.get("scan_frame_ids", training))
        scores["density_ba_lidar"] = score(stage["lidar"], truth[scan_ids])

    def evaluate(lidar, mount, world_to_camera):
        camera = np.linalg.inv(world_to_camera)
        metrics = dict(
            lidar=score(lidar, truth[scan_ids]),
            training_camera=score(camera[train_mask], truth[ids[train_mask]]),
            heldout_camera=score(camera[~train_mask], truth[ids[~train_mask]]),
        )
        if mount is not None:
            metrics["mount"] = score(mount[None], np.eye(4)[None])
        return metrics

    scores["input"] = evaluate(*first)
    mid = "corner_ba" if (output / "corner_ba/rig.npz").exists() else "image_ba"
    for label, path in [(mid, output / mid), ("final", output)]:
        with np.load(path / "rig.npz") as state:
            np.testing.assert_array_equal(np.rint(state["camera_times"] * 30).astype(int), ids)
            scores[label] = evaluate(state["lidar"], state.get("mount"), state["poses"])
    return scores
