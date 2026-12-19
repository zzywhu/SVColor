"""Compare initial, optimized and field-colored point clouds with camera trajectories."""
import argparse
import hashlib
import fcntl
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from src.run_paths import scene_directory

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src/easycolor_viewer"
DEFAULT_CACHE = ROOT / ".cache/easycolor_viewer"


def build_viewer(build_dir, jobs=4):
    """Compile the camera viewer with the ROS-free input adapter."""
    build_dir = Path(build_dir).resolve()
    binary = build_dir / "svcolor_easycolor_viewer"
    deps = Path(os.environ.get("SVBA_VIEWER_DEPS", ROOT / "third_party/viewer")).expanduser().resolve()
    digest = hashlib.sha256(str(deps).encode())
    for path in sorted(
        p for p in deps.rglob("*") if p.is_file() and p.suffix in {".h", ".hpp", ".c", ".cpp", ".inl"}
    ):
        digest.update(path.read_bytes())
    for path in sorted(
        p
        for p in SOURCE.rglob("*")
        if p.is_file()
        and (p.suffix in {".h", ".hpp", ".c", ".cpp", ".inl", ".cmake"} or p.name == "CMakeLists.txt")
    ):
        digest.update(str(path.relative_to(SOURCE)).encode())
        digest.update(path.read_bytes())
    stamp = build_dir / "source.sha256"
    identity = digest.hexdigest()
    if binary.is_file() and stamp.is_file() and stamp.read_text().strip() == identity:
        return binary
    build_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "cmake",
            "-S",
            str(SOURCE),
            "-B",
            str(build_dir),
            "-DCMAKE_BUILD_TYPE=Release",
            "-DCMAKE_PREFIX_PATH=/usr/local;/usr",
            f"-DSVBA_VIEWER_DEPS={deps}",
        ],
        check=True,
    )
    subprocess.run(["cmake", "--build", str(build_dir), "--parallel", str(jobs)], check=True)
    stamp.write_text(identity + "\n")
    return binary


@contextmanager
def input_lock(directory):
    directory.parent.mkdir(parents=True, exist_ok=True)
    with directory.with_suffix(".lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Another viewer is preparing these inputs; waiting for its cache.", flush=True)
            fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def prepare_rig_display(run, cache_root, max_points, rebuild, field_cloud=None):
    from src.viewer_cloud_cache import display_cloud

    if not (run / "DONE").is_file():
        raise ValueError(f"Point cloud evaluation is still pending: {run}")
    inputs = {
        name: run / "results/clouds" / file
        for name, file in [
            ("initial", "original.pcd"),
            ("optimized", "lidar.pcd"),
            ("field", "field.pcd"),
        ]
    }
    if field_cloud is not None:
        inputs["field"] = field_cloud
    sources = [
        *inputs.values(),
        run / "original/pose_input.txt",
        run / "pose_final.txt",
        run / "hook.json",
    ]
    stamps = [(str(path), path.stat().st_size, path.stat().st_mtime_ns) for path in sources]
    digest = hashlib.sha256(json.dumps([max_points, stamps]).encode()).hexdigest()[:20]
    directory = cache_root / f"rig_{digest}"
    with input_lock(directory):
        if (directory / "manifest.json").is_file() and not rebuild:
            return directory
        with TemporaryDirectory(dir=cache_root) as tmp:
            work = Path(tmp)
            reports = {
                name: display_cloud(path, work / f"{name}.pcd", max_points)
                for name, path in inputs.items()
            }
            shutil.copyfile(run / "original/pose_input.txt", work / "pose_init.txt")
            shutil.copyfile(run / "pose_final.txt", work / "pose_final.txt")
            hook = json.loads((run / "hook.json").read_text())
            scale = hook.get("camera_scale", hook.get("scale", 1.0))
            groups = dict(
                initial="Perturbed camera poses" if scale else "Initial camera poses",
                optimized="Visual BA",
                field="Field-guided color",
            )
            directory.mkdir(exist_ok=True)
            for path in work.iterdir():
                os.replace(path, directory / path.name)
            manifest = work / "manifest.json"
            manifest.write_text(
                json.dumps(dict(source_run=str(run), groups=groups, preparation=reports), indent=2)
            )
            os.replace(manifest, directory / manifest.name)
    return directory


def prepare_inputs(run, cache_root, *, rebuild=False, max_display_points=0, field_cloud=None):
    run = scene_directory(run)
    cache_root = Path(cache_root).resolve()
    if field_cloud is not None:
        field_cloud = Path(field_cloud).resolve(strict=True)
    # Completed runs can outlive the stage-one checkpoint they were initialized from.
    if (run / "hook.json").is_file() and (
        (run / "rig.npz").is_file() or (run / "stage1/rig.npz").is_file()
    ):
        return prepare_rig_display(run, cache_root, max_display_points, rebuild, field_cloud)
    raise ValueError("Expected an SVBA run with saved camera poses and point clouds")


def native_command(
    binary, inputs, *, validate_only=False, max_display_points=0, camera_line_width=None
):
    inputs = Path(inputs)
    command = [
        str(binary),
        "--cloud-init",
        str(inputs / "initial.pcd"),
        "--cloud-final",
        str(inputs / "optimized.pcd"),
        "--pose-init",
        str(inputs / "pose_init.txt"),
        "--pose-final",
        str(inputs / "pose_final.txt"),
        "--max-display-points",
        str(max_display_points),
    ]
    if camera_line_width is not None:
        command.extend(["--camera-line-width", str(camera_line_width)])
    if (inputs / "manifest.json").is_file():
        groups = json.loads((inputs / "manifest.json").read_text()).get("groups", {})
        if groups.get("field"):
            command.extend(["--cloud-field", str(inputs / "field.pcd")])
        if groups.get("initial"):
            command.extend(["--initial-label", groups["initial"].replace("LiDAR", "camera poses")])
    if validate_only:
        command.append("--validate-only")
    return command


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="SVColor run directory")
    parser.add_argument("--field-cloud", type=Path, help="Choose the PCD shown as Field-guided color")
    parser.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE / "inputs")
    parser.add_argument("--build-dir", type=Path, default=DEFAULT_CACHE / "build")
    parser.add_argument(
        "--max-display-points",
        type=int,
        default=0,
        help="Display-only point cap per cloud (default 0 = full); evaluation clouds are unaffected",
    )
    parser.add_argument(
        "--camera-line-width",
        type=float,
        metavar="PX",
        help="Camera frustum line width in pixels (1–10, default 2)",
    )
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument(
        "--build-only", action="store_true", help="Compile without loading data or opening a window"
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Prepare native viewer inputs without opening a window",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Load clouds/poses in the native adapter without opening a window",
    )
    parser.add_argument(
        "--rebuild", action="store_true", help="Recolor cached clouds from source training photos"
    )
    args = parser.parse_args(argv)
    if args.max_display_points < 0:
        parser.error("--max-display-points must be nonnegative")
    if args.camera_line_width is not None and not 1 <= args.camera_line_width <= 10:
        parser.error("--camera-line-width must be between 1 and 10 px")
    if args.jobs <= 0 or (not args.build_only and args.run is None):
        parser.error("Positive --jobs and --run are required (except with --build-only)")
    if not shutil.which("cmake"):
        parser.error("CMake is required to build the native EasyColor viewer")
    binary = build_viewer(args.build_dir, args.jobs)
    print("Native EasyColor viewer:", binary, flush=True)
    if args.build_only:
        return
    run = args.run
    inputs = prepare_inputs(
        run,
        args.cache_root,
        rebuild=args.rebuild,
        max_display_points=args.max_display_points,
        field_cloud=args.field_cloud,
    )
    print("Viewer inputs:", inputs, flush=True)
    if args.prepare_only:
        return
    subprocess.run(
        native_command(
            binary,
            inputs,
            validate_only=args.validate_only,
            max_display_points=args.max_display_points,
            camera_line_width=args.camera_line_width,
        ),
        check=True,
    )
