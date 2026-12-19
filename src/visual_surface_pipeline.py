"""Optimize all camera poses against multi-view tracks on fixed SV surfaces."""
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

from src.corner_schedule import verify_schedule
from src.visual_surface_solver import correct, guarded_step, radial_coeff
from src.camera_image_pyramid import scale_intrinsics
from src.colored_cloud import read_image
from src.fixed_surface_corners import image_band
from src.visual_surface_graph import VisualTracks, overlap
from src.visual_pose_step import CameraStep


def block_gain(errors, block=4):
    """Geometric mean fractional improvement per step between adjacent MAE windows."""
    if block < 1 or len(errors) < 2 * block:
        raise ValueError("Need two complete windows")
    before, after = np.asarray(errors[-2 * block:], dtype=float).reshape(2, block).mean(axis=1)
    if not np.isfinite([before, after]).all() or min(before, after) < 0:
        raise ValueError("Invalid MAE")
    return float(1 - (after / before) ** (1 / block)) if before else 0.


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def digest(p):
    with p.open("rb") as f:
        return (
            hashlib.file_digest(f, "sha256").hexdigest()
            if hasattr(hashlib, "file_digest")
            else hashlib.sha256(f.read()).hexdigest()
        )


def load_scene(data):
    from src import corner_pipeline as cp

    model = cp.SparseVoxelModel(cp.cfg.model)
    model.load(str(data / "stage1/checkpoints/density.pt"))
    model.n_samp_per_vox = 3
    model._geo_grid_pts.requires_grad_(False)
    return cp.GeometryRayField(model, far=32.0)


def cache(data, *, bank_path=None, geo=None):
    from src.dataloader.lidar_rays import lidar_origin_in_body
    from src.fixed_surface_corners import surface_normals, trace

    if geo is None:
        geo = load_scene(data)
    meta = read(data / "input/easycolor_manifest.json")
    origin = lidar_origin_in_body(meta["calibration_source"])
    with np.load(bank_path or data / "density_source/beams.npz") as bank, np.load(
        data / "stage1/rig.npz"
    ) as stage:
        sel = bank["train"]
        np.testing.assert_array_equal(bank["times"][sel], stage["times"])
        lidar = stage["lidar"]
        beams = min(192, bank["local"].shape[1])
        local = bank["local"][sel, :beams]
    origins = (lidar[:, :3, :3] @ origin) + lidar[:, :3, 3]
    world = local @ lidar[:, :3, :3].transpose(0, 2, 1) + lidar[:, None, :3, 3]
    hit = trace(geo, origins.repeat(beams, axis=0), world.reshape(-1, 3))
    ok = (hit[:, 4] > 0.94) & (np.abs(hit[:, 3]) < 0.20)
    xyz = hit[ok, :3].astype(float)
    # No timestamps, scan indices, rig or nominal camera poses enter the optimizer.
    normals = surface_normals(xyz)
    print("SV supported surfaces", len(xyz), "of", len(hit), flush=True)
    path = data / "surfaces.npz"
    temporary = path.with_suffix(".tmp.npz")
    np.savez(temporary, xyz=xyz, normals=normals)
    temporary.replace(path)


def make_graph(geo, poses, level, meta, stride, *, data, **options):
    from src.visual_surface_graph import build, overlap, select_neighbors

    with np.load(data / "surfaces.npz") as surface:
        xyz, normal = (surface[key][::stride] for key in ("xyz", "normals"))
    k = np.array(meta["intrinsics"])
    xyz, normal, views = build(
        geo, poses, k, np.array(meta["image_size"]), xyz, normal, 1973 + level, **options
    )
    G, stats = overlap(views, len(poses))
    neighbors = select_neighbors(G, np.linalg.inv(poses)[:, :3, 3])
    print("graph", level, stats, flush=True)
    return dict(
        xyz=xyz, normals=normal, views=views, G=G, neighbors=neighbors, poses=poses, stride=stride
    )


def run(spec, *, data, folder, bank_path=None):
    mid = folder / "mid"
    mid.mkdir(exist_ok=True, parents=True)
    if (folder / "coarse.json").is_file() and read(folder / "coarse.json") != spec:
        raise ValueError("Surface pyramid configuration changed")
    if (folder / "coarse_complete.json").is_file():
        marker = read(folder / "coarse_complete.json")
        last = mid / f"poses_{marker['round']:03d}.npz"
        if (
            marker["seed"] != digest(data / "original/poses.npy")
            or marker["final"] != digest(last)
            or len(read(folder / "coarse_log.json")) != marker["round"] + 1
        ):
            raise ValueError("Completed visual pyramid has changed inputs or output")
        print("Verified completed visual pyramid", folder)
        return
    if (folder / "ba_log.json").exists() or (folder / "visual_replay.json").exists():
        raise RuntimeError("Refusing to overwrite the input to an existing render run")
    save(folder / "coarse.json", spec)
    meta = read(data / "input/easycolor_manifest.json")
    poses = np.load(data / "original/poses.npy")
    n = len(poses)
    solver = CameraStep(
        poses, neural=spec["neural"], width=spec["width"], variation=spec.get("variation", 1.0)
    )
    geo = load_scene(data)
    if bank_path is not None:
        # Fresh formal runs build their tracks from this run's own density, never a scene script.
        cache(data, bank_path=bank_path, geo=geo)
    images = [read_image(meta, i) for i in range(n)]
    k = np.array(meta["intrinsics"])
    size = np.array(meta["image_size"])
    depth = spec["depth_m"]
    guarded = spec.get("guarded_surface", False)
    if guarded:
        if spec["levels"] != [4, 3, 2, 1, 0]:
            raise ValueError("Radial calibration requires the complete L4 to L0 surface pyramid")
    history = [dict(round=0, phase="initial", color_parent_levels=4, rig_mode="off")]
    np.savez(mid / "poses_000.npz", poses=poses, train_ids=np.arange(n))
    for rank, level in enumerate(spec["levels"]):
        options = {}
        if "min_depth" in spec:
            options = dict(min_depth=spec["min_depth"][rank], proximity=spec["proximity"])
        if (
            bank_path is None
            and level == 4
            and spec["stride"] == 6
            and not options
            and (data / "L4.npz").exists()
        ):
            with np.load(data / "L4.npz") as f:
                graph = dict(f)
            np.testing.assert_array_equal(graph["poses"], poses)
        else:
            graph = make_graph(geo, poses, level, meta, spec["stride"], data=data, **options)
        G, info = overlap(graph["views"], n)
        np.savez(mid / f"graph_{level}.npz", overlap=G, neighbors=graph["neighbors"])
        edge = geo.extent / (1 << (geo.max_level - level))
        sigma = np.sqrt(k[0, 0] * k[1, 1]) * edge / depth / np.sqrt(6.0)
        band = image_band(images, size, sigma)
        dims = band.shape[1:3][::-1]
        sample_k = scale_intrinsics(k, size, dims)
        tracks = VisualTracks(graph["xyz"], graph["normals"], graph["views"], band, sample_k, n)
        if guarded and level < 4:
            if level == 3:
                fit = radial_coeff(tracks, poses)
                if not np.isfinite(fit["log_slope"]):
                    raise ValueError("Insufficient radial support for brightness correction")
                save(folder / "radial_fit.json", fit)
                print("Estimated at L3 entry", fit, flush=True)
            correct(tracks, fit["log_slope"])
        angular, linear = spec["freedom"][rank]
        errors = []
        for it in range(1, spec["max_steps"] + 1):
            if guarded and level < 4:
                solver, poses, stats, update = guarded_step(solver, tracks, poses, level, edge, spec)
                stats["radial_log_slope"] = fit["log_slope"]
            else:
                h, g, stats = tracks.system(poses, spec["tangent"][rank])
                raw = solver.advance(poses, h, g, level, angular, linear, units=[0.3] * 3 + [2.0] * 3)
                poses, update = solver.apply(poses, raw, level, edge, depth)
            errors.append(stats["mean_abs"])
            end = False
            if it >= 8 and it % 4 == 0:
                stats["mae_gain_per_step"] = block_gain(errors)
                end = stats["mae_gain_per_step"] <= spec["gain"]
            if it == spec["max_steps"]:
                end = True
                stats["safety_limit"] = True
            step = len(history)
            row = dict(
                round=step,
                step=it,
                phase="visual_surface",
                image_size=dims,
                sigma_px=sigma,
                edge_m=edge,
                color_parent_levels=level,
                rig_mode="off",
                graph=info,
                pose_dof=n * (3 if level == 4 else 6),
                neural=spec["neural"] and angular is not None,
                transition="refine" if end else "stay",
                **update,
                **stats,
            )
            print(
                "step",
                step,
                "level",
                level,
                it,
                "MAE",
                round(stats["mean_abs"], 6),
                "deg",
                round(row["step_deg"], 4),
                "m",
                round(row["step_m"], 5),
                "clipped",
                row["clipped"],
                row["transition"],
                flush=True,
            )
            history.append(row)
            np.savez(mid / f"poses_{step:03d}.npz", poses=poses, train_ids=np.arange(n))
            save(folder / "coarse_log.json", history)
            if end:
                break
        del tracks, band, graph
        torch.cuda.empty_cache()
    if solver.net is not None:
        torch.save(solver.net.state_dict(), folder / "pose_mlp.pt")
    save(
        folder / "coarse_complete.json",
        dict(
            round=len(history) - 1,
            seed=digest(data / "original/poses.npy"),
            final=digest(mid / f"poses_{step:03d}.npz"),
        ),
    )


def main(root):
    cv2.setNumThreads(1)
    hook = read(root / "hook.json")
    verify_schedule(hook)
    if (root / "coarse_complete.json").exists() and not (root / "surfaces.npz").is_file():
        raise ValueError("Missing surface cache for completed visual pyramid")
    run(hook["surface_pyramid"], data=root, folder=root, bank_path=Path(hook["bank"]))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
