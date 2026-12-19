"""Independent range verification for the trained field."""
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from src.submap_density import world_rays, tensor


def heldout_scans(meta):
    source = Path(meta["source"])
    cam = json.loads(Path(meta["calibration"]).read_text())["camera"]
    traj = np.loadtxt(source / "traj.txt").reshape(-1, 4, 4)
    loc, poses = [], []
    rng = np.random.default_rng(910)
    for frame in meta["heldout_frame_ids"]:
        path = source / "results" / f"depth{frame:06d}.png"
        z = cv2.imread(str(path), cv2.IMREAD_UNCHANGED).astype("f") / meta["depth_scale"]
        y, x = np.nonzero((z > 0.1) & (z <= 10.0))
        selection = rng.choice(len(x), 1024, replace=False)
        x, y = x[selection], y[selection]
        loc.append(
            (
                np.column_stack(
                    ((x - cam["cx"]) / cam["fx"], (y - cam["cy"]) / cam["fy"], np.ones(len(x)))
                )
                * z[y, x, None]
            ).astype("f")
        )
        poses.append(traj[frame])
    return world_rays(loc, np.asarray(poses), np.arange(len(loc)))


@torch.no_grad()
def evaluate_field(field, rays):
    expected = rays.ranges
    depth, valid = [], []
    for start in range(0, len(expected), 2048):
        sl = slice(start, start + 2048)
        # A held-out batch may contain several origins.
        p = field.integrate(tensor(rays.origins[sl]), tensor(rays.directions[sl]))
        depth.extend(p["depth"].cpu().numpy())
        valid.extend((p["intersected"] & (p["mass"] > 0.8)).cpu().numpy())
    return np.abs(np.asarray(depth) - expected), np.asarray(valid)
