"""Construct the fixed-scan ray bank and fit stable or direct geometry."""
import hashlib
import json

import numpy as np

import shutil
from src.submap_density import train_field, world_rays
from src.dataloader.reader_easycolor import read_trajectory, read_xyz, timestamp_files
from src.corner_schedule import GEOMETRY_STEPS, direct_geometry_steps


def direct_geometry_preview(capture, calibration, poses, geometry, steps):
    """Match the stable geometry panels, using the same fixed, perturbed cameras."""
    from src.dataloader.reader_easycolor import capture_metadata
    from src.pure_geometry_worker import preview, preview_cameras, save
    from src.corner_schedule import direct_preview_steps

    meta = capture_metadata(capture, calibration, camera_pose_path=poses)
    views = preview_cameras(meta, poses)
    mid = geometry / "mid"
    mid.mkdir(parents=True, exist_ok=True)
    milestones = direct_preview_steps(steps)
    record = dict(
        geometry_profile="direct",
        steps=steps,
        preview_steps=milestones,
        preview_pose=str(poses),
        preview_frames=views[0].tolist(),
        camera_pose_optimization=False,
        lidar_pose_optimization=False,
    )

    def emit(model, step):
        if step in milestones:
            preview(model, *views, mid, step)
            save(
                geometry / "run.json",
                dict(record, optimizer_updates=step, status="complete" if step == steps else "running"),
            )

    return emit


def build_density_stage(
    capture,
    stage,
    *,
    scale=0.0,
    trajectory_only=False,
    fixed_lidar=True,
    direct_calibration=None,
    preview=None,
):
    origin = None
    if direct_calibration is not None:
        from src.dataloader.lidar_rays import lidar_origin_in_body

        if trajectory_only:
            raise ValueError("Direct geometry needs the full scan bank")
        origin = lidar_origin_in_body(direct_calibration)
    if not fixed_lidar:
        raise ValueError("Only the fixed trajectory solver is available")
    if scale != 0:
        raise ValueError("Fixed LiDAR trajectories require scale 0")
    direct = stage / "direct"
    direct.mkdir(parents=True, exist_ok=True)
    previous = direct / "protocol.json"
    prior = json.loads(previous.read_text()) if previous.is_file() else {}
    saved = direct / "coupled_poses.npy"
    if saved.exists() and not prior:
        raise ValueError("Saved LiDAR trajectory has no protocol")
    solver = "fixed trajectory"
    if prior and (prior["scale"] != scale or prior["solver"] != solver):
        raise ValueError("Partial geometry stage uses another trajectory")
    if prior and prior.get("origin_in_body") != (None if origin is None else origin.tolist()):
        raise ValueError("Partial geometry stage uses another LiDAR origin")
    shutil.copyfile(capture / "lidar_poses.txt", stage / "input.txt")
    times, raw = read_trajectory(stage / "input.txt")
    scans = timestamp_files(capture / "all_pcd_body", {".pcd", ".ply", ".npy", ".npz"})
    np.testing.assert_allclose([t for t, _ in scans], times, rtol=0, atol=2.0e-5)
    replica = (capture / "replica.json").is_file()
    held = (
        np.empty(0, dtype=int)
        if replica or origin is not None
        else np.linspace(1, len(times) - 2, min(len(times) - 2, 32), dtype=int)
    )
    train = np.setdiff1d(np.arange(len(times)), held)
    rng = np.random.default_rng(3721)
    beams = []
    for _, path in scans:
        xyz = read_xyz(path)
        length = np.linalg.norm(xyz if origin is None else xyz - origin, axis=1)
        xyz = xyz[(length > 0.5) & (length <= 30)]
        beams.append(xyz[rng.choice(len(xyz), 1536, replace=len(xyz) < 1536)])
    beams = np.stack(beams)
    np.savez(stage / "beams.npz", times=times, train=train, held=held, local=beams)
    times, initial, local = times[train], raw[train], beams[train]
    if (direct / "seed.npy").is_file():
        np.testing.assert_allclose(np.load(direct / "seed.npy"), initial, atol=1e-10, rtol=0)
    np.save(direct / "seed.npy", initial)
    rays = world_rays(local, initial, np.arange(len(times)), origin_in_body=origin)
    xyz = rays.origins + rays.directions * rays.ranges[:, None]
    lo, hi = xyz.min(0), xyz.max(0)
    extent = float(2 ** np.ceil(np.log2(max(hi - lo) + 4))) if replica else float(max(hi - lo) + 16)
    level = 8 if replica else int(np.floor(np.log2(extent / 0.22))) + 1
    far = 14.0 if replica else 32.0
    # Stable fits separately with rebuild_density. Direct fits the global field here.
    final_steps = 0 if trajectory_only else direct_geometry_steps(replica)
    del beams, rays, xyz
    protocol = dict(
        scale=scale,
        lidar_noise_model="none",
        solver=solver,
        first_scan_fixed=True,
        scans=len(times),
        levels=[],
        density_loss="first-return NLL",
        pose_loss=None,
        local_window_seconds=0,
        local_mapping_steps=0,
        final_mapping_steps=final_steps,
        start_sha256=hashlib.sha256((direct / "seed.npy").read_bytes()).hexdigest(),
    )
    if origin is not None:
        protocol.update(
            global_density="direct",
            scan_scope="full_capture",
            origin_in_body=origin.tolist(),
            rays_per_scan=1536 if replica else 384,
        )
    if saved.exists():
        np.testing.assert_array_equal(np.load(saved), initial)
    lidar = initial
    (direct / "protocol.json").write_text(json.dumps(protocol, indent=2))
    (direct / "pose_updates.json").write_text("[]")
    np.save(saved, lidar)
    if trajectory_only:
        return
    from src.pure_geometry_worker import TopologyBudgetExceeded

    while True:
        try:
            field = train_field(
                local if replica else local[:, ::4],
                lidar,
                np.arange(len(times)),
                ((lo + hi) / 2, extent),
                level,
                final_steps,
                223,
                far=far,
                origin_in_body=origin,
                preview=preview,
            )
            break
        except TopologyBudgetExceeded as exc:
            if level <= 1:
                raise
            level -= 1
            print(f"[density field] {exc}; retry global field at level {level}", flush=True)
    protocol["global_mapping_level"] = level
    (direct / "protocol.json").write_text(json.dumps(protocol, indent=2))
    field.model.save(str(direct / "coupled_field.pt"))


def rebuild_density(capture, calibration, sequence, out):
    """Run the stable global density schedule on the supplied training scans only."""
    from pathlib import Path
    import subprocess
    import sys
    from src.dataloader.reader_easycolor import raw_image_dir
    from src.rig_initialization import trajectory_file

    root = Path(__file__).resolve().parents[1]
    target = out / "geometry_input" / sequence
    scans = target / "all_pcd_body"
    scans.mkdir(parents=True, exist_ok=True)
    images = target / "all_image"
    if not images.exists():
        images.symlink_to(raw_image_dir(capture).resolve(), target_is_directory=True)
    rectified = capture / "all_image_undist"
    if rectified.is_dir() and not (target / "all_image_undist").exists():
        (target / "all_image_undist").symlink_to(rectified.resolve(), target_is_directory=True)
    files = timestamp_files(capture / "all_pcd_body", {".pcd", ".ply", ".npy", ".npz"})
    with np.load(out / "stage1/rig.npz") as rig, np.load(out / "density_source/beams.npz") as bank:
        ids = bank["train"]
        np.testing.assert_allclose([files[i][0] for i in ids], rig["times"], rtol=0, atol=2e-5)
        trajectory_file(target / "lidar_poses.txt", rig["times"], rig["lidar"])
        for i in ids:
            source = files[i][1]
            link = scans / source.name
            if not link.exists():
                link.symlink_to(source.resolve())
    geometry = out / "geometry"
    if not geometry.exists():
        subprocess.run(
            [
                sys.executable,
                str(root / "run_lidar_geometry.py"),
                "--sequence",
                sequence,
                "--profile",
                "stable",
                "--steps",
                str(GEOMETRY_STEPS),
                "--capture-root",
                str(target.parent),
                "--calibration",
                str(calibration.resolve()),
                "--preview-pose",
                str(out / "stage1/camera_input.txt"),
                "--output-dir",
                str(geometry),
            ],
            cwd=root,
            check=True,
        )
    record = json.loads((geometry / "run.json").read_text())
    if (
        record["status"] != "complete"
        or record.get("geometry_profile") != "stable"
        or record.get("lidar_pose_optimization") is not False
        or record["optimizer_updates"] != GEOMETRY_STEPS
        or record["steps"] != GEOMETRY_STEPS
    ):
        raise RuntimeError(f"Incomplete geometry run: {geometry}")
    return geometry / "geosvr", record["steps"]
