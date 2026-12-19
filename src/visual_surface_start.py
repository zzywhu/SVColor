"""Replay a completed visual surface pyramid and hand its poses to SH0 BA."""
import hashlib
import json

import numpy as np

from src.camera_image_pyramid import scale_intrinsics
from src.fixed_surface_corners import image_band
from src.visual_surface_graph import build, overlap, select_neighbors


def restore_visual(root, train, initial):
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    log = json.loads((root / "coarse_log.json").read_text())
    marker = json.loads((root / "coarse_complete.json").read_text())
    if marker["round"] != len(log) - 1 or marker["seed"] != digest(root / "original/poses.npy"):
        raise ValueError("Visual warm start and camera inputs disagree")
    if any(r["round"] != i or r["rig_mode"] != "off" or "mount" in r for i, r in enumerate(log)):
        raise ValueError("Expected a contiguous camera-only warm start")
    with np.load(root / "mid/poses_000.npz") as f:
        np.testing.assert_array_equal(train, f["train_ids"])
        np.testing.assert_array_equal(initial.camera, f["poses"])
    path = root / f"mid/poses_{marker['round']:03d}.npz"
    if digest(path) != marker["final"] or initial.mount is not None:
        raise ValueError("Unexpected visual checkpoint or nonempty shared mount")
    with np.load(path) as saved:
        np.testing.assert_array_equal(saved["train_ids"], train)
        if saved["poses"].shape != initial.camera.shape or not np.isfinite(saved["poses"]).all():
            raise ValueError("Invalid final camera data in the visual pyramid")
        initial.camera = saved["poses"]
    return log


def render_coarse(root, history, train, test, views, meta, images, field, geo):
    """Render fixed saved cameras, without feeding any images from replay back to BA."""
    from src.ba_replay import BAReplay
    from src.coarse_color_grid import CoarseColorGrid
    from src.corner_panels import preview
    from src.corner_sampling import sample
    from src.corner_schedule import RAYS, MID_INTERVAL

    meta_size = np.asarray(meta["image_size"])
    k = np.array(meta["intrinsics"])
    mid = root / "mid"
    replay = BAReplay(root, train, test, images, views, [])
    prev = None
    for row in history:
        n = row["round"]
        entry = history[max(1, n)]
        level = entry["color_parent_levels"]
        if prev != level:
            grid = CoarseColorGrid(field, level) if level else field
            band = image_band(images, meta_size, entry["sigma_px"])
            shape = band.shape[1:3][::-1]
            targets = band[..., ::-1] * 255.0
            K = scale_intrinsics(k, meta_size, shape)
            sample_meta = dict(meta, image_size=shape, native_audit_size=tuple(meta_size))
            replay.set_reference([targets[v] for v in replay.views])
            prev = level
            print("[SVBA] Rendering saved visual pyramid, level", level, flush=True)
        with np.load(mid / f"poses_{n:03d}.npz") as f:
            poses = f["poses"]
        display, _ = sample(grid, sample_meta, train, poses, RAYS, K, targets, 9271)
        dc = display.fit(poses)[0]
        if n:
            row.update(replay.append(n, grid, poses, dc, None, render_size=shape))
        if n % MID_INTERVAL == 0 or row.get("transition") == "refine":
            preview(
                mid,
                n,
                views,
                train,
                targets,
                poses,
                K,
                grid,
                geo,
                dc,
                final_step=-1,
                display_size=tuple(meta_size),
            )
        del dc, display
    (root / "visual_replay.json").write_text(json.dumps(history, indent=2))
    return replay


def graph_for_render(root, spec, geo, poses, meta, level):
    with np.load(root / spec["surfaces"]) as bank:
        xyz, normals = (bank[name][:: spec["stride"]] for name in ("xyz", "normals"))
    _, _, views = build(
        geo,
        poses,
        np.asarray(meta["intrinsics"]),
        np.asarray(meta["image_size"]),
        xyz,
        normals,
        3000 + level,
        proximity=spec["proximity"],
    )
    G, stats = overlap(views, len(poses))
    neighbors = select_neighbors(G, np.linalg.inv(poses)[:, :3, 3], spec["neighbors"])
    np.savez(root / f"mid/render_graph_{level}.npz", neighbors=neighbors, overlap=G)
    print("[SVBA] Render graph", level, stats, flush=True)
    return neighbors
