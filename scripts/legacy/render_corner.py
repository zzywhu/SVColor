"""Render native-resolution images from a saved joint SVColor scene."""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))

import argparse
from pathlib import Path

import cv2
import numpy as np

from src.dataloader.pose_inputs import camera_table
from src.joint_training import load_scene, render_view


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scene", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--poses",
        type=Path,
        help="Novel camera matrices; idx timestamp and 12 world-to-camera entries",
    )
    p.add_argument("--frame", type=int, help="Render a single stored camera")
    args = p.parse_args()
    scene, state = load_scene(args.scene)
    k = np.asarray(state["intrinsics"])
    w, h = state["image_size"]
    frames = state["frames"]
    settings = state["settings"]
    backend = settings.get("full_image_backend", "octree") if settings.get("full_image") else "cpu"
    if args.poses:
        rows = np.loadtxt(args.poses, ndmin=2)
        poses = camera_table(
            args.poses, [dict(timestamp=float(t)) for t in np.sort(rows[:, 1])]
        )
        ids = range(len(poses))
    else:
        poses = np.array([frame["w2c"] for frame in frames])
        ids = [args.frame] if args.frame is not None else range(len(poses))
    args.output.mkdir(parents=True, exist_ok=True)
    for i in ids:
        rgb, _, _ = render_view(
            scene, poses[i], k, w, h, state["degree"],
            backend=backend,
        )
        if not cv2.imwrite(
            str(args.output / f"{i:06d}.png"), (rgb[..., ::-1] * 255).astype(np.uint8)
        ):
            raise OSError("Could not write image")


if __name__ == "__main__":
    main()
