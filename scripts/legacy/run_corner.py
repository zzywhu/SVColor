"""Jointly refine camera poses and an SVRaster radiance field with LiDAR supervision."""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))

import argparse
import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path
from time import perf_counter
from zoneinfo import ZoneInfo

from src.dataloader.reader_easycolor import capture_metadata
from src.lidar_field import fit_lidar_geometry
from src.colored_cloud import evaluate_pose_pair
from src.dataloader.pose_inputs import (
    camera_table,
    split_frame_indices,
    write_camera_table,
)
from src.track_free_pose import optimize_poses

ROOT = Path(__file__).resolve().parents[2]


def component(value):
    if not value or Path(value).name != value or value in {".", ".."}:
        raise argparse.ArgumentTypeError("Expected a single directory name")
    return value


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_report(out, record):
    temp = out / "run.json.tmp"
    temp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    temp.replace(out / "run.json")


def run_corner_pipeline(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--dataset",
        type=component,
        default="EasyColor",
        help="Dataset name in output paths",
    )
    p.add_argument(
        "--capture-root",
        type=Path,
        default=Path("/media/zzy/T7/SLAM_DATASET/EasyColor-Dataset/r3lio"),
        help="Parent directory of raw sequence folders",
    )
    p.add_argument(
        "--calibration",
        type=Path,
        default=ROOT / "cfg/easycolor_r3lio_calibration.yaml",
    )
    p.add_argument("--mode", choices=("joint", "pose"), default="joint")
    p.add_argument(
        "--scene-steps",
        type=int,
        default=20000,
        help="Number of RGB scene updates in joint mode",
    )
    p.add_argument(
        "--pose-every",
        type=int,
        default=313,
        help="Scene updates between camera refinement blocks",
    )
    p.add_argument("--adapt-every", type=int, default=1000)
    p.add_argument(
        "--split-priority",
        choices=("uniform", "contribution"),
        default="uniform",
        help="Rank subdivisions by uniform ray error or by rendered contribution and projected size",
    )
    p.add_argument("--rgb-rays", type=int, default=4096, help="Pixels per update in sampled mode")
    p.add_argument("--full-image", action="store_true",
                   help="Optimize every native pixel of one image in each RGB update")
    p.add_argument("--full-image-backend", choices=("octree", "tile"), default="octree",
                   help="Use CUDA octree traversal or SVRaster tile bins for full-image RGB")
    p.add_argument("--full-image-chunk-rays", type=int, default=600000,
                   help="Maximum rays rendered at once in full-image mode")
    p.add_argument("--far-voxels", action="store_true",
                   help="Learn a coarse RGB volume behind the LiDAR field in joint mode")
    p.add_argument("--balance-rgb-regions", action="store_true",
                   help="Balance LiDAR foreground and background RGB losses without far voxels")
    p.add_argument("--sh-every", type=int, default=4000)
    p.add_argument(
        "--test-every",
        type=int,
        default=8,
        help="Reserve every Nth frame for evaluation. Zero trains on all views and skips view scores",
    )
    p.add_argument("--skip-mesh", action="store_true")
    p.add_argument("--sequence", type=component, default="Campus_obj")
    p.add_argument(
        "--data-dir",
        type=Path,
        help="Explicit raw capture or existing prepared sequence",
    )
    p.add_argument(
        "--initial-pose",
        type=Path,
        help="Timestamped EasyColor world-to-camera matrix file",
    )
    p.add_argument(
        "--geometry",
        type=Path,
        help="Optionally reuse a frozen external SVRaster checkpoint directory",
    )
    p.add_argument("--output-root", type=Path, default=ROOT / "output")
    p.add_argument(
        "--rounds",
        type=int,
        default=64,
        help="Pose-only mode refinement rounds",
    )
    args = p.parse_args(argv)
    if args.mode != "joint" and (args.far_voxels or args.balance_rgb_regions or args.full_image):
        p.error("--far-voxels, --balance-rgb-regions and --full-image require joint mode")
    if args.full_image_backend == "tile" and not args.full_image:
        p.error("--full-image-backend tile requires --full-image")
    if (
        min(
            args.scene_steps, args.pose_every, args.rgb_rays, args.rounds,
            args.sh_every, args.full_image_chunk_rays,
        )
        < 1
        or args.adapt_every < 0
        or args.test_every < 0
        or args.test_every == 1
    ):
        p.error("Budgets must be positive; adapt-every and test-every also accept zero")
    data = (args.data_dir or args.capture_root / args.sequence).resolve()
    if args.data_dir and (data / "easycolor.json").is_file():
        meta = json.loads((data / "easycolor.json").read_text())
    else:
        meta = capture_metadata(data, args.calibration)
    train_ids, test_ids = split_frame_indices(len(meta["frames"]), args.test_every)
    source = (args.initial_pose or Path(meta["source"], "pose/pose_init.txt")).resolve()
    started = datetime.now(ZoneInfo("Asia/Shanghai"))
    out = (
        args.output_root.resolve()
        / args.dataset
        / args.sequence
        / started.strftime("%Y%m%d_%H%M%S")
    )
    out.mkdir(parents=True, exist_ok=False)
    begin = perf_counter()
    record = dict(
        status="running",
        started_at=started.isoformat(),
        dataset=args.dataset,
        sequence=args.sequence,
        data_dir=str(data),
        source_capture=meta["source"],
        initial_pose=str(source),
        calibration=meta["calibration_source"],
        calibration_sha256=meta["calibration_sha256"],
        trajectory_sha256=meta["trajectory_sha256"],
        frames=len(meta["frames"]),
        test_every=args.test_every,
        train_frames=train_ids.tolist(),
        test_frames=test_ids.tolist(),
        image_size=meta["image_size"],
        mode=args.mode,
        rounds=args.rounds if args.mode == "pose" else None,
        pose_convention="OpenCV world-to-camera, translation in metres",
    )
    write_report(out, record)
    print(f"Output: {out}", flush=True)
    try:
        shutil.copyfile(source, out / "pose_init.txt")
        record["initial_pose_sha256"] = sha256(out / "pose_init.txt")
        initial = camera_table(out / "pose_init.txt", meta["frames"])
        if args.geometry:
            import yaml
            from src.sparse_voxel_model import SparseVoxelModel

            directory = args.geometry.resolve()
            config = directory / "config.yaml"
            model = SparseVoxelModel(**yaml.safe_load(config.read_text())["model"])
            iteration = model.load_iteration(str(directory))
            checkpoint = directory / "checkpoints" / f"iter{iteration:06d}_model.pt"
            record["geometry"] = dict(
                source="external_checkpoint",
                checkpoint=str(checkpoint),
                config_sha256=sha256(config),
                sha256=sha256(checkpoint),
            )
        else:
            model, record["geometry"] = fit_lidar_geometry(meta)
        write_report(out, record)
        if args.mode == "joint":
            from src.joint_training import (
                JointSettings,
                train_joint,
                load_scene,
                export_mesh,
            )

            settings = JointSettings(
                steps=args.scene_steps,
                pose_every=args.pose_every,
                adapt_every=args.adapt_every,
                split_priority=args.split_priority,
                rgb_rays=args.rgb_rays,
                full_image=args.full_image,
                full_image_backend=args.full_image_backend,
                full_image_chunk_rays=args.full_image_chunk_rays,
                far_voxels=args.far_voxels,
                balance_rgb_regions=args.balance_rgb_regions,
                test_every=args.test_every,
                sh_every=args.sh_every,
            )
            final, details = train_joint(
                meta,
                initial,
                model,
                out,
                settings,
                train_ids=train_ids,
                test_ids=test_ids,
            )
            record["joint"] = details
            if not args.skip_mesh:
                scene, checkpoint = load_scene(out / "scene.pt")
                record["mesh"] = export_mesh(
                    scene,
                    meta,
                    final,
                    train_ids,
                    checkpoint["degree"],
                    out / "mesh.ply",
                )
                del scene
        else:
            train_meta = dict(meta, frames=[meta["frames"][i] for i in train_ids])
            optimized, details = optimize_poses(
                train_meta, initial[train_ids], model, args.rounds
            )
            final = initial.copy()
            final[train_ids] = optimized
            details["frames"] = len(final)
            record.update(details)
        del model
        write_camera_table(
            out / "pose_final.txt",
            [dict(frame, w2c=pose) for frame, pose in zip(meta["frames"], final)],
        )
        # Use the serialized poses so the evaluation can be reproduced.
        summary = evaluate_pose_pair(
            out,
            meta,
            initial,
            camera_table(out / "pose_final.txt", meta["frames"]),
            train_ids=train_ids,
            test_ids=test_ids,
        )
        record["status"] = "complete"
        print(json.dumps(summary, indent=2), flush=True)
    except BaseException as error:
        record.update(status="failed", error=str(error))
        raise
    finally:
        record["total_seconds"] = perf_counter() - begin
        write_report(out, record)



if __name__ == "__main__":
    run_corner_pipeline(sys.argv[1:])
