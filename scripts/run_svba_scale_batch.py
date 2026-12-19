"""Run a named, durable serial batch through the complete official SVBA launcher."""
import argparse
from contextlib import nullcontext
import csv
from datetime import datetime
from zoneinfo import ZoneInfo
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pose_perturbation import camera_noise_plan, jitter_exposures
from src.easycolor_calibration import DATA_ROOT, mounted_path
from src.corner_schedule import (
    schedule,
    verify_schedule,
    FIELD_COLORING_PROTOCOL,
    GEOMETRY_STEPS,
    STABLE_GEOMETRY_DATASETS,
    verify_visual_geometry,
)
from src.geosvr_backend import GEOPYTHON as PYTHON

LOCK = Path(os.environ.get("SVBA_BATCH_LOCK", ROOT / "output/experiments/benchmark.lock"))


def stamp():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def capture_path(plan, case):
    if not case.get("image_subdir") and not case.get("exclude_images"):
        return Path(case["capture"])
    return ROOT / "output/experiments" / plan["name"] / "inputs" / case["dataset"] / case["sequence"]


def prepare_capture(plan, case):
    """Use the dataset's existing timestamp subset without thinning the scans."""
    if not case.get("image_subdir") and not case.get("exclude_images"):
        return
    source = Path(case["capture"])
    target = capture_path(plan, case)
    target.mkdir(parents=True, exist_ok=True)
    for name in ("all_image", "all_image_undist", "all_pcd_body", "lidar_poses.txt", "pose"):
        if name in ("all_image", "all_image_undist") and case.get("exclude_images"):
            originals = source / name
            if not originals.exists() and name == "all_image_undist":
                continue
            images = target / name
            if images.is_symlink():
                raise ValueError(f"Refusing to modify a symlinked image directory: {images}")
            images.mkdir(exist_ok=True)
            selected = {
                p.name: p
                for p in originals.iterdir()
                if p.is_file() and p.name not in case["exclude_images"]
            }
            if (
                len(selected) != case["expected_frames"]
                or set(p.name for p in images.iterdir()) - selected.keys()
            ):
                raise ValueError("Unexpected image selection for " + case["sequence"])
            for filename, original in selected.items():
                link = images / filename
                if not link.exists():
                    link.symlink_to(original.resolve(strict=True))
                if not link.samefile(original):
                    raise ValueError(f"Existing image points to a different source: {link}")
            continue
        original = source / (case.get("image_subdir", name) if name == "all_image" else name)
        link = target / name
        if not link.exists():
            link.symlink_to(original.resolve(strict=True))
        if not link.samefile(original):
            raise ValueError(f"Existing capture points to a different source: {link}")


def check_sensor_policy(plan, case):
    if plan.get("lidar_scale", 0) != 0 or case.get("optimize_replica_lidar"):
        raise ValueError(
            "This historical batch requires LiDAR BA or perturbation. Use a camera-only configuration."
        )


def command(plan, case):
    check_sensor_policy(plan, case)
    out = ROOT / "output" / case["dataset"] / case["sequence"] / plan["name"]
    extra = []
    if "direct_all_scans" in case:
        extra.append("--direct-all-scans" if case["direct_all_scans"] else "--stable-geometry")
    if plan.get("refine_exposure_time"):
        raise ValueError("Time correction is not a visual BA objective")
    noise = camera_noise_plan(plan["camera_scale"], plan.get("time_jitter_ms"))
    extra.extend(["--time-jitter-ms", str(noise["time_jitter_ms"])])
    return out, [
        str(PYTHON),
        str(ROOT / "run_svcolor.py"),
        "--dataset",
        case["dataset"],
        "--sequence",
        case["sequence"],
        "--capture",
        str(capture_path(plan, case)),
        "--calibration",
        case["calibration"],
        "--camera-scale",
        str(plan["camera_scale"]),
        "--out",
        str(out),
        *extra,
    ]


def validate(out, case, plan):
    import numpy as np
    from src.dataloader.reader_easycolor import read_trajectory

    hook = json.loads((out / "hook.json").read_text())
    if (hook["camera_scale"], hook["lidar_scale"]) != (
        plan["camera_scale"],
        plan.get("lidar_scale", 0),
    ):
        raise ValueError("Wrong perturbation scales")
    if hook.get("camera_initialization") != "timestamp-lidar-calibration-all-frames-v4":
        raise ValueError("Unexpected camera initialization")
    if hook["lidar_scale"] or hook.get("lidar_ba_rounds") != 0:
        raise ValueError("Expected unperturbed and fixed LiDAR poses")
    verify_schedule(hook)
    expected = schedule()
    noise = camera_noise_plan(plan["camera_scale"], plan.get("time_jitter_ms"))
    if any(hook.get(k) != v for k, v in noise.items()):
        raise ValueError("Unexpected joint extrinsic / exposure perturbation")
    expected.update(noise)
    validate_adaptive_ba(out, expected)
    if case.get("direct_all_scans", False) or case["dataset"] not in STABLE_GEOMETRY_DATASETS:
        verify_visual_geometry(out, direct_all_scans=True)
    elif case["dataset"] in STABLE_GEOMETRY_DATASETS:
        verify_visual_geometry(out, direct_all_scans=False)
        if not (out / "geometry/mid" / f"{GEOMETRY_STEPS:06d}.png").is_file():
            raise ValueError(f"Missing final geometry preview in {out}")
    with np.load(out / "stage1/rig.npz") as st, np.load(out / "rig.npz") as final:
        np.testing.assert_array_equal(st["lidar"], final["lidar"])
        np.testing.assert_array_equal(st["lidar"], st["seed"])
        if {"mount", "bodies", "time_correction_s", "corrected_exposure_times"} & set(final.files):
            raise ValueError("Camera-only BA must not estimate a mount, body or exposure time")
        capture = Path(json.loads((out / "input/easycolor_manifest.json").read_text())["source"])
        times, raw = read_trajectory(capture / "lidar_poses.txt")
        exposure, _ = jitter_exposures(
            final["camera_times"], times[[0, -1]], expected["time_jitter_ms"], expected["noise_seed"]
        )
        np.testing.assert_array_equal(exposure, final["exposure_times"])
        np.testing.assert_array_equal(exposure, np.load(out / "original/exposure_times.npy"))
        with np.load(out / "density_source/beams.npz") as bank:
            np.testing.assert_array_equal(times[bank["train"]], st["times"])
            np.testing.assert_array_equal(raw[bank["train"]], st["lidar"])
            if case["dataset"] == "Replica":
                replica = json.loads((capture / "replica.json").read_text())
                np.testing.assert_array_equal(bank["train"], np.arange(case["expected_frames"]))
                np.testing.assert_array_equal(times, final["camera_times"])
                np.testing.assert_array_equal(
                    replica["scan_frame_ids"], np.rint(times * 30).astype(int)
                )
                if not case.get("direct_all_scans"):
                    geometry = json.loads((out / "geometry/run.json").read_text())
                    if geometry["training_data"]["scans"] != len(times):
                        raise ValueError("Replica geometry requires every sampled depth frame")
    for name in [
        "DONE",
        "final_output_complete.json",
        "field_coloring/colored.pcd",
        "field_coloring/report.json",
        "results/metrics.json",
        "results/reprojection.png",
        "results/detail.png",
        "results/ba_progress.gif",
        "pose_final.txt",
        "lidar_poses.txt",
        "density.pt",
    ]:
        if not (out / name).is_file() or (out / name).stat().st_size == 0:
            raise ValueError(f"Incomplete output: {name}")
    if json.loads((out / "final_output_complete.json").read_text())["status"] != "complete":
        raise ValueError("Native output not complete")
    with np.load(out / "rig.npz") as rig:
        np.testing.assert_array_equal(rig["train_ids"], np.arange(case["expected_frames"]))
        np.testing.assert_array_equal(
            np.sort(np.r_[rig["color_train_ids"], rig["evaluation_ids"]]),
            np.arange(case["expected_frames"]),
        )
        if np.intersect1d(rig["color_train_ids"], rig["evaluation_ids"]).size:
            raise ValueError("Evaluation RGB used for coloring")
        sources = rig["color_train_ids"].copy()
    report = json.loads((out / "field_coloring/report.json").read_text())
    np.testing.assert_array_equal(report["source_train_ids"], sources)
    native = json.loads((out / "results/metrics.json").read_text())
    if (
        report["protocol"] != FIELD_COLORING_PROTOCOL
        or "recovery" not in report
        or native["field_coloring"]["protocol"] != report["protocol"]
    ):
        raise ValueError("Field cloud or reprojection metrics need the multiview recovery pass")
    if sha(capture / "lidar_poses.txt") != sha(out / "original/lidar_poses.txt"):
        raise ValueError("LiDAR input changed")
    metrics = native["reprojection"]["metrics"]
    return dict(
        native_colored_points=report["observed"],
        camera_frames=case["expected_frames"],
        coloring_protocol=report["protocol"],
        recovered_points=report["recovery"]["recovered"],
        native_psnr_db=metrics["field_psnr_common_db"],
        native_ssim=metrics["field_ssim_common"],
        lidar_reprojection_psnr_db=metrics["lidar_psnr_common_db"],
        lidar_reprojection_ssim=metrics["lidar_ssim_common"],
        metric_scope="Native per-run stage-common mask; not Table 1 comparison cohort",
        all_frame_poses_optimized=True,
        evaluation_rgb_excluded_from_coloring=True,
        fixed_lidar_verified=True,
    )


def validate_adaptive_ba(out, expected):
    """Check the actual level exits and pose handoff instead of assuming round 96."""
    import numpy as np
    from src.photometric_schedule import PhotometricSchedule

    log = json.loads((out / "ba_log.json").read_text())
    exits = [r for r in log if r.get("transition") in ("refine", "densify", "stop")]
    visual = "visual_surface_start" in expected
    if [r["color_parent_levels"] for r in exits] != (
        [4, 3, 2, 1, 0, 1, 0, 0] if visual else [4, 3, 2, 1, 0, 0]
    ):
        raise ValueError("Incomplete L4-L0 schedule")
    if [r["round"] for r in log] != list(range(len(log))):
        raise ValueError("Nonconsecutive pose history")
    with np.load(out / "mid/poses_000.npz") as start:
        np.testing.assert_allclose(
            start["poses"], np.load(out / "original/poses.npy"), rtol=0, atol=1e-8
        )
        frames = len(start["poses"])
    first = exits[4 if visual else 0]["round"] + 1
    if visual:
        if json.loads((out / "coarse.json").read_text()) != expected["surface_pyramid"]:
            raise ValueError("Surface pyramid configuration mismatch")
        guard = expected["surface_validation"]
        fit = json.loads((out / "radial_fit.json").read_text())
        if not np.isfinite(fit["log_slope"]):
            raise ValueError("Invalid surface brightness correction")
        if any(r["rig_mode"] != "off" or "mount" in r or "tie" in r for r in log):
            raise ValueError("Unexpected rig constraint")
    for r in log[1:first]:
        level = r["color_parent_levels"]
        if not visual:
            if level != 4 or r["pose_dof"] != 3 or r["step_m"] != 0:
                raise ValueError("Expected shared rotation-only L4 in historical run")
            continue
        if (
            r["phase"] != "visual_surface"
            or not r["neural"]
            or r["pose_dof"] != frames * (3 if level == 4 else 6)
            or (level == 4 and r["step_m"] != 0)
        ):
            raise ValueError("Incorrect camera-only pyramid update")
        if level in guard["levels"]:
            trial = r["trials"][-1]
            if (
                r["radial_log_slope"] != fit["log_slope"]
                or r["chosen"] != trial["model"]
                or not (trial["change_pct"] < 0 and trial["kept"] >= guard["retained_min"])
            ):
                raise ValueError("Invalid surface update")
    cfg = expected["photometric_schedule"]
    rule = PhotometricSchedule(
        expected["trial_start_level"], fixed_tail=expected["camera_only_dense_tail"], **cfg
    )
    for row in log[first:]:
        if row["color_parent_levels"] != rule.level or row["dense_sampling"] != rule.dense:
            raise ValueError("Unexpected SH0 sampling level")
        mode, dof = (
            ("off", 6 * frames)
            if visual or rule.dense
            else ("shared", 6)
            if rule.level == 3
            else ("soft", 6 * (frames + 1))
        )
        if (row["rig_mode"], row["pose_dof"]) != (mode, dof):
            raise ValueError("Unexpected pose freedoms")
        if rule.dense and (
            "tie" in row or row["fixed_color"] or row.get("mount") != exits[-2].get("mount")
        ):
            raise ValueError("Expected free poses and live colors in the dense tail")
        if row["schur_steps"] != expected["lm_steps_per_round"] or row["camera_coverage"] != frames:
            raise ValueError("Incomplete color elimination or camera coverage")
        info = rule.update(row.get("pre_average_db", row["audit_db"]), row["accepted"], None)
        if info.get("transition") != row.get("transition"):
            raise ValueError("Inconsistent SH0 transition")
    if not rule.done or log[-1].get("averaged_rounds") != cfg["average_window"]:
        raise ValueError("Missing final SH0 average")
    with np.load(out / "rig.npz") as final, np.load(
        out / "mid" / f"poses_{log[-1]['round']:03d}.npz"
    ) as last:
        np.testing.assert_array_equal(last["poses"], final["poses"])


def read_failed_ba(out, cmd):
    failure = json.loads((out / "batch_failure.json").read_text())
    hook = json.loads((out / "hook.json").read_text())
    verify_schedule(hook)
    history = json.loads((out / "ba_log.json").read_text())
    exits = [
        r["round"]
        for r in history
        if r["phase"] == "corner"
        and r.get("transition") == "refine"
        and r.get("color_parent_levels") == 1
    ]
    if len(exits) != 1:
        raise ValueError("Recovery needs the rendering L1 checkpoint")
    coarse = exits[0]
    if (
        failure["status"] != "failed"
        or failure["command"] != cmd
        or "CUDA out of memory" not in (out / "train.log").read_text()[-4096:]
        or not (out / "corner_ba/rig.npz").is_file()
        or (out / "rig.npz").exists()
        or [r["round"] for r in history[: coarse + 1]] != list(range(coarse + 1))
    ):
        raise ValueError(f"Not a resumable fine-stage OOM: {out}")
    verify_visual_geometry(out)
    return coarse


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--config", type=Path, default=ROOT / "cfg/experiments/self_collected_camera_s1.json"
    )
    p.add_argument(
        "--exclusive-batch",
        action="store_true",
        help="Keep the benchmark lock between consecutive cases in this batch",
    )
    p.add_argument(
        "--resume-oom",
        action="store_true",
        help="Retry verified CUDA OOMs from the saved coarse camera checkpoint",
    )
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    plan = json.loads(args.config.read_text())
    plan.setdefault("lidar_scale", 0.0)
    plan["time_jitter_ms"] = camera_noise_plan(plan["camera_scale"], plan.get("time_jitter_ms"))[
        "time_jitter_ms"
    ]
    if not plan["name"].replace("_", "").isalnum():
        raise ValueError("Unsafe run name")
    for case in plan["cases"]:
        if (
            case["dataset"] not in {"EasyColor", "Replica", "fastlivo2", "OxfordSpires"}
            or not case["sequence"].replace("_", "").replace("-", "").isalnum()
        ):
            raise ValueError(case)
        check_sensor_policy(plan, case)
        for key in ("capture", "calibration"):
            value = Path(case[key])
            if not value.is_absolute():
                base = ROOT if value.parts[0] == "cfg" else DATA_ROOT.parent
                value = base / value
            case[key] = str(mounted_path(value))
        if not Path(case["capture"]).is_dir() or not Path(case["calibration"]).is_file():
            raise FileNotFoundError(case)
        if case.get("image_subdir"):
            if case["dataset"] != "fastlivo2" or case["image_subdir"] != "all_image_sub5":
                raise ValueError(case)
            if (
                len(list((Path(case["capture"]) / case["image_subdir"]).glob("*.png")))
                != case["expected_frames"]
            ):
                raise ValueError("Camera subset differs from the configured frame count")
    if args.dry_run:
        print(
            json.dumps(
                [dict(label=c["label"], command=command(plan, c)[1]) for c in plan["cases"]], indent=2
            )
        )
        return
    batch_name = plan.get("batch_name", plan["name"])
    if not batch_name.replace("_", "").isalnum():
        raise ValueError("Unsafe batch name")
    folder = ROOT / "output/experiments" / batch_name
    folder.mkdir(parents=True, exist_ok=True)
    # Prevent two detached controllers for the same batch.
    with (folder / "controller.lock").open("a") as controller_lock, (
        LOCK.open("a") if args.exclusive_batch else nullcontext()
    ) as batch_lock:
        fcntl.flock(controller_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        progress = folder / "progress.json"
        if progress.is_file():
            completed = json.loads(progress.read_text())
            if completed.get("status") == "complete" and completed.get("config_sha256") == sha(
                args.config
            ):
                if all(
                    all(c.get(k) == v for k, v in validate(command(plan, c)[0], c, plan).items())
                    for c in completed["cases"]
                ):
                    print(stamp(), "All completed outputs verified", flush=True)
                    return
        dump(
            folder / "controller.json",
            dict(
                pid=os.getpid(),
                config=str(args.config.resolve()),
                log=os.path.realpath("/proc/self/fd/1"),
            ),
        )
        sources = sorted(
            [
                *ROOT.glob("*.py"),
                *(ROOT / "scripts").glob("*.py"),
                *(ROOT / "src").rglob("*.py"),
                *(ROOT / "cuda/src").glob("*.*"),
            ]
        )
        source_hashes = {str(s.relative_to(ROOT)): sha(s) for s in sources}
        state = dict(
            status="running",
            pid=os.getpid(),
            started=stamp(),
            config=str(args.config.resolve()),
            config_sha256=sha(args.config),
            camera_scale=plan["camera_scale"],
            lidar_scale=plan["lidar_scale"],
            time_jitter_ms=plan["time_jitter_ms"],
            official_launcher="run_svcolor.py",
            serialization_lock=str(LOCK),
            source_sha256=source_hashes,
            current=None,
            cases=[dict(**c, status="pending", output=str(command(plan, c)[0])) for c in plan["cases"]],
        )

        def save():
            dump(progress, state)
            fields = [
                "label",
                "sequence",
                "status",
                "total_seconds",
                "native_colored_points",
                "native_psnr_db",
                "native_ssim",
                "lidar_reprojection_psnr_db",
                "lidar_reprojection_ssim",
                "output",
            ]
            with (folder / "summary.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader()
                for c in state["cases"]:
                    writer.writerow({k: c.get(k, "") for k in fields})

        def stop(signum, frame):
            raise KeyboardInterrupt(f"Stopped by signal {signum}")

        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        save()
        for case in state["cases"]:
            out, cmd = command(plan, case)
            state["current"] = case["label"]
            case["status"] = "waiting_for_lock"
            save()
            print(stamp(), "WAIT", case["label"], flush=True)
            child = None
            try:
                with nullcontext(batch_lock) if batch_lock is not None else LOCK.open("a") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    prepare_capture(plan, case)
                    if (out / "final_output_complete.json").is_file():
                        result = validate(out, case, plan)
                        for filename in ("batch_result.json", "batch_failure.json"):
                            if (out / filename).is_file():
                                old = json.loads((out / filename).read_text())
                                for key in (
                                    "command",
                                    "started",
                                    "finished",
                                    "total_seconds",
                                    "returncode",
                                ):
                                    if key in old:
                                        case[key] = old[key]
                                break
                        case.update(result, status="complete", reused_complete=True)
                        dump(out / "batch_result.json", case)
                        (out / "batch_failure.json").unlink(missing_ok=True)
                        save()
                        continue
                    failed = out / "batch_failure.json"
                    if args.resume_oom and failed.is_file():
                        previous = read_failed_ba(out, cmd)
                        backup = folder / "failed_attempts" / case["sequence"] / str(time.time_ns())
                        backup.mkdir(parents=True)
                        for name in (
                            "batch_run.json",
                            "batch_failure.json",
                            "launcher.log",
                            "train.log",
                            "ba_log.json",
                        ):
                            shutil.copy2(out / name, backup / name)
                        case.update(
                            resumed_from_round=previous,
                            reused_geometry=True,
                            previous_attempt=str(backup),
                            coarse_sha256=sha(out / "corner_ba/rig.npz"),
                        )
                    elif out.exists() and any(out.iterdir()):
                        marker = out / "prepared_geometry.json"
                        if (
                            case.get("direct_all_scans")
                            or not marker.is_file()
                            or any(
                                (out / n).exists()
                                for n in ("ba_log.json", "rig.npz", "corner_ba", "batch_run.json")
                            )
                        ):
                            raise FileExistsError(
                                f"Partial output preserved; explicit review required before resuming: {out}"
                            )
                        verify_visual_geometry(out)
                        proof = json.loads(marker.read_text())
                        for name in (
                            "stage1/checkpoints/density.pt",
                            "stage1/rig.npz",
                            "original/poses.npy",
                            "hook.json",
                        ):
                            if sha(out / name) != proof[name]:
                                raise ValueError(f"Changed prepared input: {name}")
                        case["reused_geometry"] = True
                    else:
                        out.mkdir(parents=True, exist_ok=True)
                    case.update(status="running", started=stamp(), command=cmd)
                    save()
                    dump(
                        out / "batch_run.json",
                        dict(
                            batch=str(progress),
                            camera_scale=plan["camera_scale"],
                            lidar_scale=plan["lidar_scale"],
                            time_jitter_ms=plan["time_jitter_ms"],
                            command=cmd,
                            started=case["started"],
                            native_final_outputs_required=True,
                        ),
                    )
                    print(stamp(), "START", case["label"], flush=True)
                    before = time.monotonic()
                    with (out / "launcher.log").open("wb") as log:
                        child_env = os.environ.copy()
                        if "resumed_from_round" in case:
                            child_env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
                        child = subprocess.Popen(
                            cmd,
                            cwd=ROOT,
                            stdout=log,
                            stderr=subprocess.STDOUT,
                            start_new_session=True,
                            env=child_env,
                        )
                        case["worker_pid"] = child.pid
                        save()
                        code = child.wait()
                    case.update(
                        returncode=code, total_seconds=time.monotonic() - before, finished=stamp()
                    )
                    if code:
                        raise RuntimeError(
                            f'Official SVBA exited with code {code}; see {out/"launcher.log"}'
                        )
                    if (
                        "coarse_sha256" in case
                        and sha(out / "corner_ba/rig.npz") != case["coarse_sha256"]
                    ):
                        raise ValueError("Coarse checkpoint changed during OOM recovery")
                    case.update(validate(out, case, plan), status="complete")
                    dump(out / "batch_result.json", case)
                    (out / "batch_failure.json").unlink(missing_ok=True)
                    print(stamp(), "COMPLETE", case["label"], case["total_seconds"], flush=True)
            except KeyboardInterrupt:
                if child and child.poll() is None:
                    os.killpg(child.pid, signal.SIGTERM)
                    try:
                        child.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid, signal.SIGKILL)
                        child.wait()
                case.update(status="interrupted", finished=stamp())
                state.update(status="interrupted", finished=stamp())
                save()
                raise
            except Exception as error:
                case.update(status="failed", reason=str(error), finished=stamp())
                dump(out / "batch_failure.json", case)
                print(stamp(), "FAILED", case["label"], str(error), flush=True)
            save()
        state.update(
            status="complete"
            if all(c["status"] == "complete" for c in state["cases"])
            else "finished_with_failures",
            current=None,
            finished=stamp(),
        )
        save()
        print(stamp(), state["status"], flush=True)


if __name__ == "__main__":
    main()
