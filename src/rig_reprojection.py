"""Color each stage with its own scan trajectory and training-camera poses."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from src.dataloader.reader_easycolor import timestamp_files
from src.lidar_coloring import build_lidar_colored_clouds, COLORING_PROTOCOL


def protocols(root):
    stage = "corner_ba" if (root / "corner_ba/rig.npz").is_file() else "image_ba"
    with np.load(root / stage / "rig.npz") as state:
        train = np.sort(state["color_train_ids"] if 'color_train_ids' in state else state["train_ids"])
        image_ba = state["poses"]
    initial = np.load(root / "original/poses.npy")
    if initial.shape != image_ba.shape:
        raise ValueError("Original and BA camera tables differ")
    return training_scan_meta(root), train, {"original": initial, stage: image_ba}


def training_scan_meta(root):
    """Use the same measured returns before and after camera BA."""
    meta = json.loads((root / "input/easycolor_manifest.json").read_text())
    scans = root / "input/scans/all_pcd_body"
    scans.mkdir(parents=True, exist_ok=True)
    files = timestamp_files(
        Path(meta["source"]) / "all_pcd_body", {".pcd", ".ply", ".npy", ".npz"}
    )
    settings = json.loads((root / "hook.json").read_text())
    with np.load(settings["bank"]) as bank:
        indices = bank["train"]
        np.testing.assert_allclose(
            [files[i][0] for i in indices], bank["times"][indices], rtol=0, atol=0.00002
        )
    for i in indices:
        file = files[i][1].resolve()
        link = scans / file.name
        if not link.exists():
            link.symlink_to(file)
    return dict(meta, source=str(scans.parent))


def add_stage_clouds(root, *, corner_dir=None, include_corner=True):
    root = Path(root)
    meta, train, tables = protocols(root)
    if not include_corner:
        tables.pop("corner_ba", None)
    paths = {k: root / k / "lidar_poses.txt" for k in tables}
    dest = root / "results/clouds"
    dest.mkdir(parents=True, exist_ok=True)
    targets = {
        k: (corner_dir if k == "corner_ba" and corner_dir is not None else dest)
        / f"{k}.pcd"
        for k in tables
    }
    def current(name):
        report = dest / f"{name}.json"
        return (targets[name].exists() and report.is_file()
                and json.loads(report.read_text()).get("protocol") == COLORING_PROTOCOL)
    tables = {k: v for k, v in tables.items() if not current(k)}
    if tables:
        with TemporaryDirectory(dir=dest) as work:
            reports = build_lidar_colored_clouds(
                Path(work),
                meta,
                tables,
                train,
                dict(depth_min=0.5, depth_max=80.0, coloring_max_range=30.0),
                lidar_trajectories=paths,
                progress=True,
            )
            for k, report in reports.items():
                (dest / f"{k}.json").write_text(json.dumps(report, indent=2))
                (Path(work) / f"{k}.pcd").replace(targets[k])


def score_stages(root):
    from src.colored_cloud import CloudRenderer
    from src.shared_svraster_eval import score_clouds

    root = Path(root)
    meta, train, tables = protocols(root)
    folder = root / "results"
    with np.load(root / "rig.npz") as final:
        np.testing.assert_array_equal(train, np.sort(final["color_train_ids"] if 'color_train_ids' in final else final["train_ids"]))
        if "evaluation_ids" in final:
            expected = np.setdiff1d(np.arange(len(meta["frames"])), train)
            if not np.array_equal(np.sort(final["evaluation_ids"]), expected):
                raise ValueError("Scoring-heldout RGB must be excluded from color sources")
        tables["lidar"] = tables["field"] = final["poses"]
    test = np.setdiff1d(np.arange(len(meta["frames"])), train)
    labels = dict(
        original="Input pose / LiDAR",
        image_ba="Image BA / LiDAR",
        corner_ba="Corner BA / LiDAR",
        lidar="Final pose / LiDAR",
        field="Final pose / SV color",
    )
    if "corner_ba" in tables:
        # Corner-only runs already have the final Z-buffer cloud at round 64.
        hook = json.loads((root / "hook.json").read_text())
        joint = hook.get("joint_ba_rounds", 16) > 0
        # Adaptive BA enters refinement at L0 without a fixed round count.
        refined = "photometric_schedule" in hook or hook.get("detail_ba_rounds", 0) > 0
        if refined:
            labels.update(corner_ba="Coarse BA / LiDAR", lidar="Refined BA / LiDAR")
        elif not joint:
            tables.pop("corner_ba")
            labels["lidar"] = "Corner BA / LiDAR"
        with TemporaryDirectory(dir=folder) as tmp:
            add_stage_clouds(root, corner_dir=Path(tmp), include_corner=joint or refined)
            for name in ("original", "lidar", "field"):
                (Path(tmp) / f"{name}.pcd").symlink_to(
                    (folder / "clouds" / f"{name}.pcd").resolve()
                )
            renderer = CloudRenderer(Path(tmp), list(tables), *meta["image_size"])
            from src.corner_panels import ReprojectionPanels

            panels = ReprojectionPanels(hook["sequence"], joint=joint, refined=refined)
            scores = score_clouds(
                renderer,
                folder,
                meta,
                tables,
                test,
                stem="reprojection",
                labels=labels,
                preview_callback=panels,
            )
            panels.save(folder)
            return scores
    add_stage_clouds(root)
    renderer = CloudRenderer(folder / "clouds", list(tables), *meta["image_size"])
    return score_clouds(
        renderer, folder, meta, tables, test, stem="reprojection", labels=labels
    )
