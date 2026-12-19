"""Fixed LiDAR geometry, coarse and refined visual BA and density-guided coloring."""
import argparse
from datetime import datetime
from zoneinfo import ZoneInfo
import json
import os
from pathlib import Path
import shutil
import sys
import cv2
import numpy as np
from src.dataloader.pose_inputs import camera_table, initial_camera_file, write_camera_table
from src.dataloader.reader_easycolor import capture_metadata, read_trajectory
from src.geosvr_input import export
from src.pose_perturbation import (
    MOUNT_TRANSLATION_CM_PER_SCALE,
    MOUNT_ROTATION_DEG_PER_SCALE,
    TIME_JITTER_MS_PER_SCALE,
    camera_noise_plan,
    write_mount_jitter_input,
)
from src.rig_initialization import INITIALIZATION_PROTOCOL
from src.corner_schedule import (
    DEFAULT_CAMERA_SCALE,
    GEOMETRY_STEPS,
    STABLE_GEOMETRY_DATASETS,
    schedule,
    verify_schedule,
    verify_visual_geometry,
    direct_geometry_steps,
)


def prepare_camera_input(
    capture,
    calibration,
    original,
    camera_scale,
    *,
    exposure_times=None,
    time_jitter_ms=None,
    legacy_axis=False,
):
    """Use the calibration here to generate benchmark poses, never as a BA prior."""
    original.mkdir(exist_ok=True)
    source = initial_camera_file(capture, calibration, None, original, exposure_times=exposure_times)
    table = original / "pose_input.txt"
    write_mount_jitter_input(
        source,
        table,
        capture / "lidar_poses.txt",
        Path(calibration),
        camera_noise_plan(camera_scale, time_jitter_ms, legacy_axis=legacy_axis),
    )
    frames = capture_metadata(capture, calibration, camera_pose_path=table)["frames"]
    poses = camera_table(table, frames)
    np.save(original / "poses.npy", poses)
    write_camera_table(table, [dict(f, w2c=p) for f, p in zip(frames, poses)])
    return source


def run_ba(root, out):
    """Release surface-stage GPU memory before the SH0 solve and native output."""
    from src.training_log import logged_worker

    from src.geosvr_backend import UPSTREAM
    cwd = UPSTREAM
    if not (out / "rig.npz").is_file():
        cmd = [sys.executable, "-m", "src.visual_surface_pipeline", str(out)]
        log = "surface_resume.log" if (out / "coarse_complete.json").exists() else "surface.log"
        with logged_worker(cmd, out / log, cwd=cwd):
            pass
    cmd = [sys.executable, str(root / "scripts/recover_paper_oom.py"), "--worker", str(out)]
    with logged_worker(cmd, out / "train.log", cwd=cwd):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    from src.easycolor_calibration import calibration_path, capture_root

    parser.add_argument("--evaluate-only", type=Path, metavar="RUN",
                        help="Recompute the common-mask reprojection scores from a completed SVBA run")
    parser.add_argument("--stage", type=Path, help="Reuse a compatible fixed-trajectory density stage")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show resolved scene, protocol and output without starting GPU training",
    )
    parser.add_argument(
        "--geometry-only",
        action="store_true",
        help="Prepare camera inputs and stop after fixed geometry, before BA",
    )
    parser.add_argument(
        "--spires-frame-stride",
        type=int,
        default=3,
        help="Oxford Spires camera stride (default 3 for 24 GB GPUs, 1 for all synced photos)",
    )
    parser.add_argument("--replica-frame-stride", type=int, default=10)
    parser.add_argument("--replica-pixel-stride", type=int, default=8)
    parser.add_argument("--sequence", default=None)
    parser.add_argument(
        "--dataset", choices=["EasyColor", "Replica", "fastlivo2", "KITTI", "OxfordSpires"]
    )
    parser.add_argument("--capture-root", type=Path)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument(
        "--lidar-scale", type=float, default=0.0, help="Compatibility option; only 0 is supported"
    )
    camera = parser.add_mutually_exclusive_group()
    camera.add_argument(
        "--camera-scale",
        type=float,
        help=f"Per unit: shared {MOUNT_TRANSLATION_CM_PER_SCALE:g} cm, "
        f"{MOUNT_ROTATION_DEG_PER_SCALE:g} deg and +/-{TIME_JITTER_MS_PER_SCALE:g} ms per frame.",
    )
    camera.add_argument("--scale", type=float, help="Alias for --camera-scale (LiDAR is fixed)")
    parser.add_argument(
        "--time-jitter-ms",
        type=float,
        help="Override the exposure jitter half-width in ms (default 10 times scale)",
    )
    parser.add_argument("--capture", type=Path, default=None)
    parser.add_argument("--out", "--output-dir", type=Path)
    geometry = parser.add_mutually_exclusive_group()
    geometry.add_argument(
        "--direct-all-scans", action="store_true", help="Use Direct geometry with the same visual BA"
    )
    geometry.add_argument(
        "--stable-geometry",
        action="store_true",
        help="Stable 10,000-step geometry with coarse parent colors (default)",
    )
    args = parser.parse_args()
    if args.evaluate_only is not None:
        folder = args.evaluate_only.resolve(strict=True)
        verify_schedule(json.loads((folder / "hook.json").read_text()))
        target = folder / "results/metrics.json"
        report = json.loads(target.read_text())
        if args.dry_run:
            print(target)
            return
        from src.geosvr_backend import save
        from src.rig_reprojection import score_stages
        from src.lidar_coloring import COLORING_PROTOCOL, SCAN_HALF_WINDOW_S
        report["reprojection"] = dict(score_stages(folder), coloring_protocol=COLORING_PROTOCOL,
                                      source_scan_half_window_seconds=SCAN_HALF_WINDOW_S)
        save(target, report)
        print(json.dumps(report["reprojection"]["metrics"], indent=2))
        return
    dataset = args.dataset or ("Replica" if args.sequence == "room0" else "EasyColor")
    if args.stage and (args.direct_all_scans or args.stable_geometry):
        parser.error("A supplied density stage already defines its geometry profile")
    if args.stable_geometry and dataset not in STABLE_GEOMETRY_DATASETS:
        parser.error("Stable geometry is unavailable for this dataset")
    args.direct_all_scans = not args.stage and (
        args.direct_all_scans or dataset not in STABLE_GEOMETRY_DATASETS
    )
    if args.lidar_scale != 0:
        parser.error("LiDAR pose perturbation is disabled. Use --camera-scale or --scale.")
    if dataset == "OxfordSpires":
        from src.oxford_spires import SEQUENCE, select_capture

        if args.spires_frame_stride < 1:
            parser.error("Expected a positive --spires-frame-stride")
        args.sequence = args.sequence or SEQUENCE
    args.sequence = args.sequence or {"Replica": "room0", "KITTI": "07"}.get(dataset, "Campus_obj")
    if args.camera_scale is None:
        args.camera_scale = DEFAULT_CAMERA_SCALE if args.scale is None else args.scale
    if not np.isfinite(args.camera_scale) or args.camera_scale < 0:
        parser.error("--camera-scale must be finite and nonnegative")
    scales = dict(
        lidar_scale=args.lidar_scale,
        camera_scale=args.camera_scale,
        independent_camera_input=True,
        camera_initialization=INITIALIZATION_PROTOCOL,
        camera_pose_scope="all-frames",
        heldout_scope="point-coloring-only",
    )
    scales.update(lidar_noise_model="none", lidar_ba_protocol="fixed", lidar_ba_rounds=0)
    try:
        scales.update(camera_noise_plan(args.camera_scale, args.time_jitter_ms))
    except ValueError as exc:
        parser.error(str(exc))
    args.capture = (args.capture or capture_root(dataset, args.capture_root) / args.sequence).resolve()
    rebuild = not (args.stage or args.direct_all_scans)
    direct_steps = direct_geometry_steps(dataset == "Replica")
    out = (
        args.out
        or root
        / "output"
        / dataset
        / args.sequence
        / datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S")
    ).resolve()
    plan = schedule()
    stage = args.stage.resolve() if args.stage else out / "density_source"
    if args.dry_run:
        stable = rebuild or (
            args.stage
            and (stage.parent / "stage1/checkpoints/density.pt").is_file()
            and not (stage / "direct/coupled_field.pt").is_file()
        )
        print(
            json.dumps(
                dict(
                    dataset=dataset,
                    sequence=args.sequence,
                    capture=str(args.capture),
                    output=str(out),
                    **scales,
                    image_stride=args.spires_frame_stride
                    if dataset == "OxfordSpires"
                    else args.replica_frame_stride
                    if dataset == "Replica"
                    else 1,
                    global_density="stable"
                    if stable
                    else "direct"
                    if args.direct_all_scans
                    else "provided or direct",
                    geometry_steps=GEOMETRY_STEPS
                    if stable
                    else direct_steps
                    if args.direct_all_scans
                    else None,
                    **plan,
                ),
                indent=2,
            )
        )
        return
    out.mkdir(parents=True, exist_ok=True)
    if (out / "DONE").exists():
        raise FileExistsError(f"Completed run: {out}")
    if (out / "hook.json").exists():
        saved = json.loads((out / "hook.json").read_text())
        if saved.get("pipeline") != "corner_ba":
            raise ValueError(
                "Output belongs to another training pipeline. Choose a fresh output directory."
            )
        verify_schedule(saved)
        if saved.get("time_jitter_ms") != scales["time_jitter_ms"]:
            raise ValueError(
                f"Existing run uses --time-jitter-ms {saved.get('time_jitter_ms')}. "
                "Use that setting to resume or choose a fresh output directory."
            )
        if any(saved.get(k) != v for k, v in scales.items()):
            raise ValueError(
                "Existing run has a different camera initialization, perturbation or trajectory"
            )
        if (saved.get("dataset"), saved.get("sequence")) != (dataset, args.sequence):
            raise ValueError("Existing run belongs to another sequence")
        if args.stage and Path(saved["bank"]).resolve() != (stage / "beams.npz").resolve():
            raise ValueError("Incompatible saved density source")
        if (
            not (out / "rig.npz").is_file()
            and not (
                plan.get("camera_only_dense_tail")
                and (out / "corner_ba/rig.npz").is_file()
                and (out / "ba_log.json").is_file()
            )
            and ((out / "ba_log.json").exists() or (out / "corner_ba/rig.npz").exists())
        ):
            raise ValueError(
                "Partial adaptive BA lacks the rolling pose window. Use a fresh output directory."
            )
        if not args.stage:
            verify_visual_geometry(out, direct_all_scans=args.direct_all_scans)
    print(
        f"[SVColor] {dataset}/{args.sequence} | fixed LiDAR | camera S{args.camera_scale:g} "
        f"| exposure +/-{scales['time_jitter_ms']:g} ms | {out}",
        flush=True,
    )
    cv2.setNumThreads(1)
    if dataset == "OxfordSpires":
        if (out / "hook.json").exists() and saved.get("image_stride") != args.spires_frame_stride:
            raise ValueError("Image stride differs from the saved run")
        args.capture = select_capture(args.capture, out, args.spires_frame_stride)
    if dataset == "Replica":
        from src.replica_capture import prepare_replica

        base = args.capture
        args.capture = out / "capture" / dataset / args.sequence
        if not (args.capture / "replica.json").exists():
            intrinsic = args.calibration or (
                base / "cam_params.json"
                if (base / "cam_params.json").exists()
                else base.parent / "cam_params.json"
            )
            prepare_replica(
                base,
                intrinsic,
                args.capture,
                frame_stride=args.replica_frame_stride,
                pixel_stride=args.replica_pixel_stride,
            )
        replica = json.loads((args.capture / "replica.json").read_text())
        if not replica.get("scan_frame_ids") or "camera_drift_interval" not in replica:
            raise ValueError(
                "Legacy Replica scan subset. Use a fresh output directory for all-depth training."
            )
        calibration = args.capture / "calibration.yaml"
    else:
        calibration = calibration_path(args.capture, args.calibration, dataset)
    original = out / "original"
    if not (out / "hook.json").exists():
        camera_source = prepare_camera_input(
            args.capture, calibration, original, args.camera_scale, time_jitter_ms=args.time_jitter_ms
        )
    if (
        not args.stage
        and not (out / "hook.json").exists()
        and not (stage / "direct/coupled_field.pt").is_file()
    ):
        from src.soft_rig_initialization import build_density_stage, direct_geometry_preview

        preview = (
            direct_geometry_preview(
                args.capture, calibration, original / "pose_input.txt", out / "geometry", direct_steps
            )
            if args.direct_all_scans
            else None
        )
        build_density_stage(
            args.capture,
            stage,
            scale=args.lidar_scale,
            trajectory_only=rebuild,
            fixed_lidar=True,
            direct_calibration=calibration if args.direct_all_scans else None,
            preview=preview,
        )
        del preview
        import gc, torch

        gc.collect()
        torch.cuda.empty_cache()
    if not (out / "hook.json").exists():
        direct = stage / "direct"
        spec = json.loads((direct / "protocol.json").read_text())
        if args.direct_all_scans:
            from src.dataloader.lidar_rays import lidar_origin_in_body

            if (
                spec.get("scan_scope") != "full_capture"
                or spec.get("global_density") != "direct"
                or spec.get("origin_in_body") != lidar_origin_in_body(calibration).tolist()
                or spec.get("final_mapping_steps") != direct_steps
            ):
                raise ValueError("Direct geometry settings differ from saved stage")
            plan.update(
                global_density="direct",
                scan_scope="full_capture",
                origin_in_body=spec["origin_in_body"],
                geometry_steps=direct_steps,
            )
        if (
            spec["scale"] != 0
            or spec["solver"] != "fixed trajectory"
            or spec["levels"]
            or json.loads((direct / "pose_updates.json").read_text()) != []
        ):
            raise ValueError("The geometry stage must use fixed, unperturbed LiDAR poses")
        path = out / "stage1/checkpoints"
        path.mkdir(parents=True, exist_ok=True)
        shutil.copy2(direct / "pose_updates.json", path.parent / "pose_updates.json")
        protocol = {
            k: spec[k]
            for k in (
                "scale",
                "first_scan_fixed",
                "scans",
                "solver",
                "levels",
                "density_loss",
                "pose_loss",
                "local_window_seconds",
                "local_mapping_steps",
                "final_mapping_steps",
                "start_sha256",
            )
        }
        for key in (
            "global_mapping_level",
            "local_density_backend",
            "ba_extent_m",
            "surface_cells_m",
            "damping",
            "global_density",
            "scan_scope",
            "origin_in_body",
            "rays_per_scan",
        ):
            if key in spec:
                protocol[key] = spec[key]
        with np.load(stage / "beams.npz") as bank:
            capture_times, capture_lidar = read_trajectory(args.capture / "lidar_poses.txt")
            np.testing.assert_allclose(bank["times"], capture_times, rtol=0, atol=2e-5)
            times = bank["times"][bank["train"]]
            raw_times, raw = read_trajectory(stage / "input.txt")
            np.testing.assert_allclose(times, raw_times[bank["train"]], rtol=0, atol=1e-5)
            seed = np.load(direct / "seed.npy")
            np.testing.assert_allclose(seed, raw[bank["train"]], atol=1e-7)
            np.testing.assert_array_equal(seed, capture_lidar[bank["train"]])
        lidar = np.load(direct / "coupled_poses.npy")
        np.testing.assert_array_equal(lidar, seed)
        protocol.update(**scales, camera_source=str(camera_source))
        shutil.copy2(stage / "input.txt", original / "lidar_poses.txt")
        np.savez(path.parent / "rig.npz", times=times, seed=seed, lidar=lidar)
        table = path.parent / "camera_input.txt"
        shutil.copy2(original / "pose_input.txt", table)
        if args.stage and not (direct / "coupled_field.pt").is_file():
            source = stage.parent
            verify_visual_geometry(source)
            prior = json.loads((source / "hook.json").read_text())
            if (prior["dataset"], prior["sequence"]) != (dataset, args.sequence):
                raise ValueError("Incompatible geometry sequence")
            with np.load(source / "stage1/rig.npz") as ref:
                np.testing.assert_array_equal(ref["times"], times)
                np.testing.assert_array_equal(ref["lidar"], lidar)
            shutil.copy2(source / "stage1/config.yaml", path.parent / "config.yaml")
            shutil.copy2(source / "stage1/checkpoints/density.pt", path / "density.pt")
            protocol.update(final_mapping_steps=GEOMETRY_STEPS, global_density="stable")
            plan.update(global_density="stable", geometry_steps=GEOMETRY_STEPS)
        elif rebuild:
            from src.soft_rig_initialization import rebuild_density

            geo, steps = rebuild_density(args.capture, calibration, args.sequence, out)
            protocol.update(final_mapping_steps=steps, global_density="stable")
            plan.update(global_density="stable", geometry_steps=steps)
            shutil.copy2(geo / "config.yaml", path.parent / "config.yaml")
            model = geo / "checkpoints" / f"iter{steps:06d}_model.pt"
            if not (path / "density.pt").exists():
                os.link(model, path / "density.pt")
        else:
            shutil.copy2(direct / "coupled_field.pt", path / "density.pt")
            (path.parent / "config.yaml").write_text("model:\n  density_mode: exp_linear_11\n")
        (path.parent / "protocol.json").write_text(
            json.dumps(dict(protocol, coarse_registration=False, source=str(direct)), indent=2)
        )
        export(
            args.capture,
            calibration,
            table,
            out / "input",
            camera_pixels="opencv",
            all_lidar_scans=dataset == "Replica",
        )
        hook = dict(
            **plan,
            output=str(out),
            bank=str((stage / "beams.npz").resolve()),
            stage1_source=str(direct),
            dataset=dataset,
            sequence=args.sequence,
            image_stride=args.spires_frame_stride
            if dataset == "OxfordSpires"
            else args.replica_frame_stride
            if dataset == "Replica"
            else 1,
            **scales,
        )
        (out / "hook.json").write_text(json.dumps(hook, indent=2))
    if args.geometry_only:
        if not args.stage:
            verify_visual_geometry(out, direct_all_scans=args.direct_all_scans)
        print("[SVColor] Geometry and camera inputs ready", out, flush=True)
        return
    run_ba(root, out)


if __name__ == "__main__":
    main()
