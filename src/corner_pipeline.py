"""Fixed-geometry camera refinement, rendering and measured-return coloring."""
from pathlib import Path
from tempfile import TemporaryDirectory
from itertools import count
from types import SimpleNamespace
import json
import sys
import time
import cv2
import numpy as np
import torch

from src.config import cfg
from src.sparse_voxel_model import SparseVoxelModel
from src.corner_schedule import LM, RAYS, MID_INTERVAL, SURFACE_CURVATURE, verify_schedule
from src.dc_schur import enable
from src.surface_curvature_dc import constrain, surface_graph
from src.corner_panels import preview, visibility, progress, Sight, comparison_plots
from src.corner_sampling import sample, extend_samples, grid_ids, sampling_grid
from src.corner_ray_pose import SH0RayField
from src.lidar_geometry import GeometryRayField
from src.exposure_knots import ExposureKnots
from src.soft_rig_ba import State, optimize
from src.rig_initialization import trajectory_file
from src.dataloader.pose_inputs import write_camera_table, pose_and_coloring_indices
from src.colored_cloud import read_image
from src.lidar_coloring import build_lidar_colored_clouds
from src.field_coloring import export_field_colors
from src.rig_results import preview_views, trajectory
from src.rig_reprojection import protocols, score_stages


def snapshot(dest, state, meta, seed, train, test, stamps, times):
    dest.mkdir(exist_ok=True)
    poses = seed.copy()
    poses[train] = state.camera
    if len(train) != len(seed):
        raise ValueError("All cameras must be optimized before coloring")
    trajectory_file(dest / "lidar_poses.txt", times, state.lidar)
    write_camera_table(dest / "pose_final.txt", [dict(f, w2c=p) for f, p in zip(meta["frames"], poses)])
    np.savez(
        dest / "pending.npz",
        times=times,
        lidar=state.lidar,
        camera_times=np.array([f["timestamp"] for f in meta["frames"]]),
        exposure_times=stamps,
        poses=poses,
        train_ids=train,
        color_train_ids=np.setdiff1d(np.arange(len(seed)), test),
        evaluation_ids=test,
    )
    (dest / "pending.npz").replace(dest / "rig.npz")


def restore_state(saved, initial, ids=slice(None)):
    if ("mount" in saved) != (initial.mount is not None):
        raise ValueError("Cannot resume a different camera BA objective")
    return State(saved["poses"][ids], None, initial.lidar, None)


def solve(root, hook, model, meta, train, test, images, views):
    mid = root / "mid"
    k = np.asarray(meta["intrinsics"])
    seed = np.load(root / "original/poses.npy")
    from src.ba_replay import BAReplay
    from src.camera_image_pyramid import pyramid_level, blur_sigma, display_target
    from src.coarse_color_grid import CoarseColorGrid
    from src.cross_view_color_level import select_level
    from src.photometric_schedule import PhotometricSchedule
    from src.ray_multiview import RayMultiview
    from src.visual_surface_start import restore_visual, render_coarse, graph_for_render
    from src.virtual_color_refinement import DetailPhoto, select_detail

    verify_schedule(hook)
    stamps = np.load(root / "original/exposure_times.npy")
    if stamps.shape != (len(seed),) or not np.isfinite(stamps).all() or np.any(np.diff(stamps) <= 0):
        raise ValueError("Invalid perturbed camera exposure times")
    np.testing.assert_array_equal(train, np.arange(len(seed)))
    with np.load(root / "stage1/rig.npz") as stage:
        times = stage["times"]
        initial = State(seed[train], None, stage["lidar"], None)
    field = SH0RayField(model, near=0.02, far=32.0)
    geo = GeometryRayField(model, far=32.0)
    scene = SimpleNamespace(uncapped_camera_steps=True)
    start = time.monotonic()
    state = initial
    records = []
    visual_start = hook["visual_surface_start"]
    multiview_spec = hook["ray_multiview"]
    selection = hook["color_selection"]
    corner = root / "corner_ba"
    resume_l0 = (corner / "rig.npz").exists() and (root / "ba_log.json").exists()
    rotation_log = restore_visual(root, train, initial)
    if (root / "visual_replay.json").is_file():
        saved_log = json.loads((root / "visual_replay.json").read_text())
        if len(saved_log) != len(rotation_log):
            raise ValueError("Visual replay length mismatch")
        rotation_log = saved_log
        replay_gif = BAReplay(root, train, test, images, views, rotation_log)
    else:
        replay_gif = render_coarse(root, rotation_log, train, test, views, meta, images, field, geo)
    if resume_l0:
        history = json.loads((root / "ba_log.json").read_text())
        exit_l1 = [
            r["round"]
            for r in history
            if r["phase"] == "corner"
            and r.get("transition") == "refine"
            and r["color_parent_levels"] == 1
        ]
        if len(exit_l1) != 1:
            raise ValueError("Missing visual L1 checkpoint")
        records = history[len(rotation_log) : exit_l1[0] + 1]
        replay_gif = BAReplay(root, train, test, images, views, rotation_log + records)

    native_field = field
    photo, audit = sample(field, meta, train, initial.camera, RAYS, k, images)
    start_levels = select_level(
        root, field, meta, train, initial.camera, k, images, photo, audit, selection
    )
    trial = hook["trial_start_level"]
    scores = json.loads((root / "color_level.json").read_text())["scores"]
    if not any(r["level"] == trial and np.isfinite(r.get("mse", np.nan)) for r in scores):
        raise ValueError("The configured SH0 level needs finite cross-view support")
    print(f"[SVBA] Cross-view choice L{start_levels}, trial start L{trial}", flush=True)
    start_levels = trial
    field = CoarseColorGrid(field, start_levels)
    print("Coarse SH0 grid", field.color_level, field.color_size, field.color_count, flush=True)
    photo.field = audit.field = field
    total = None
    retry = hook["schur_precision_retry"]
    detail = None
    first = len(records) + 1
    if resume_l0:
        with np.load(corner / "rig.npz") as saved:
            np.testing.assert_array_equal(train, saved["train_ids"])
            np.testing.assert_array_equal(initial.lidar, saved["lidar"])
            state = restore_state(saved, initial, train)
        print("[SVBA] Replaying L0 after round", records[-1]["round"], flush=True)
    if records:
        if selection and records[0].get("color_parent_levels") != start_levels:
            raise ValueError("Checkpoint used a different initial SH0 level")
        start -= records[-1]["elapsed_s"]
    controller = PhotometricSchedule(start_levels, fixed_tail=True, **hook["photometric_schedule"])
    active = start_levels
    if resume_l0:
        controller.level = 0
    detail_started = False
    # Reuse the original, fixed selection/audit samples. Only the optimization
    # rays are stratified, and old partial checkpoints keep their sampling law.
    sampling = hook.get("camera_sampling", "stratified")
    if sampling not in ("stratified", "random"):
        raise ValueError(f"Unknown camera sampling mode {sampling}")
    spatial = (records[-1].get("camera_sampling", "random") if records else sampling) == "stratified"
    offset = rotation_log[-1]["round"] if rotation_log else 0
    for step in count(first):
        output_step = offset + step
        switched = active != controller.level
        if switched:
            active = controller.level
            field = CoarseColorGrid(native_field, active) if active else native_field
            audit.field = field
            print(f"[SVBA] Round {step} starts SH0 L{active}", flush=True)
        refining = not active
        if refining and not detail_started:
            detail_started = True
            detail = select_detail(
                field,
                meta,
                train,
                state.camera,
                k,
                images,
                corner,
                mode=hook["subdivision_mode"],
                fraction=hook["support_budget_fraction"],
                support_budget=True,
                save_probe=False,
            )
            if detail is not None:
                audit = DetailPhoto(audit, detail)
            torch.cuda.empty_cache()
        if step == first or switched:
            image_level = min(active, hook.get("max_image_level", 2))
            multiplier = hook.get("blur_multiplier", 1.0)
            sigma_px = blur_sigma(image_level, multiplier)
            sample_meta, sample_k, sample_images = pyramid_level(
                meta,
                k,
                images,
                train,
                active,
                max_level=image_level,
                native_blur=True,
                blur_multiplier=multiplier,
            )
            print("[SVBA] Single-ray pyramid", sample_meta["image_size"], sample_k.tolist(), flush=True)
            replay_gif.set_reference(
                [
                    display_target(images[j], sample_meta["image_size"], sigma_px)
                    for j in np.searchsorted(train, replay_gif.views)
                ]
            )
            neighbors = graph_for_render(root, visual_start, geo, state.camera, meta, active)
            multiview = RayMultiview(
                geo, sample_images, train, meta["image_size"], neighbors=neighbors, **multiview_spec
            )
        photo, _ = sample(
            field,
            sample_meta,
            train,
            state.camera,
            RAYS,
            sample_k,
            sample_images,
            9207 + step,
            spatial=spatial,
        )
        dense = controller.dense
        if dense:
            extra, _ = sample(
                field,
                sample_meta,
                train,
                state.camera,
                hook["dense_rays_per_camera"] - RAYS,
                sample_k,
                sample_images,
                109207 + step,
                spatial=spatial,
                previous=photo if spatial else None,
            )
            photo = extend_samples(photo, extra, len(train))
            del extra
        if spatial:
            size = sample_meta["image_size"]
            grid = sampling_grid(size, RAYS)
            cells = grid_ids(photo.pixels, size, grid)
            total_cells = grid[0] * grid[1]
            hits = np.bincount(photo.ids * total_cells + cells, minlength=len(train) * total_cells)
            covered = np.count_nonzero(hits.reshape(len(train), total_cells), axis=1)
        if detail is not None:
            photo = DetailPhoto(photo, detail)
        if switched or (step - 1) % 16 == 0:
            graph = surface_graph(field, meta, train, state.camera, k, sample_images)
        constrain(enable(photo, precision_retry=retry, shared_pose=False), graph, SURFACE_CURVATURE)
        photo.cache = None
        tracks = multiview.bind(photo, state.camera, step)
        state, accepted = optimize(scene, state, [photo, tracks], steps=LM)
        np.testing.assert_array_equal(state.lidar, initial.lidar)
        dc, e, loss = photo.fit(state.camera)
        err = audit.predict(state.camera, dc)[0] - audit.target
        audit_db = float(-10 * err.square().mean().clamp_min(1e-12).log10())
        decision = controller.update(audit_db, sum(accepted), state)
        if controller.done:
            total = step
            np.savez(mid / f"poses_{output_step:03d}_raw.npz", poses=state.camera, train_ids=train)
            decision.update(pre_average_db=audit_db, averaged_rounds=len(controller.tail))
            state = controller.mean_state(model._geo_grid_pts.detach())
            photo.cache = None
            dc, e, loss = photo.fit(state.camera)
            err = audit.predict(state.camera, dc)[0] - audit.target
        replay_info = replay_gif.append(output_step, field, state.camera, dc, detail)
        row = dict(
            **replay_info,
            round=output_step,
            phase="detail" if refining else "corner",
            accepted=sum(accepted),
            camera_rays=len(photo.ids),
            camera_coverage=len(np.unique(photo.ids)),
            lidar_rays=0,
            audit_db=float(-10 * err.square().mean().clamp_min(1e-12).log10()),
            photo_cost=loss,
            elapsed_s=time.monotonic() - start,
        )
        row.update(rig_mode="off", pose_dof=6 * len(train), rig_weights=None, fixed_color=False)
        row["camera_steps"] = scene.camera_steps
        row["ray_multiview"] = tracks.stats
        row["blur_sigma_px"] = sigma_px
        if spatial:
            row.update(
                camera_sampling="stratified",
                image_grid=grid,
                occupied_cells_per_view=dict(
                    min=int(covered.min()), median=float(np.median(covered)), max=int(covered.max())
                ),
            )
            width = sample_meta["image_size"][0]
            indices = (
                photo.ids * sample_meta["image_size"][1] + photo.pixels[:, 1]
            ) * width + photo.pixels[:, 0]
            unique = np.bincount(
                np.unique(indices) // np.prod(sample_meta["image_size"]), minlength=len(train)
            )
            row["unique_pixels_per_view"] = dict(
                min=int(unique.min()), median=float(np.median(unique)), max=int(unique.max())
            )
        row.update(
            image_size=sample_meta["image_size"],
            camera_observations=len(photo.ids),
            image_intrinsics=sample_k.tolist(),
            rays_per_observation=1,
        )
        row["color_parent_levels"] = active
        row.update(decision, dense_sampling=dense)
        if refining:
            row["detail_corners"] = detail.count - 1 if detail is not None else 0
        if retry:
            row["schur_retries"] = len(photo.schur_retries)
            row["schur_steps"] = len(photo.schur_log)
        print("[SVBA]", json.dumps(row), flush=True)
        records.append(row)
        (root / "ba_log.json").write_text(json.dumps(rotation_log + records, indent=2))
        if output_step % MID_INTERVAL == 0 or decision.get("transition") in (
            "refine",
            "densify",
            "stop",
        ):
            np.savez(mid / f"poses_{output_step:03d}.npz", poses=state.camera, train_ids=train)
            display, _ = sample(
                field, sample_meta, train, state.camera, RAYS, sample_k, sample_images, 9271
            )
            if detail is not None:
                display = DetailPhoto(display, detail)
            # Use the full RGB only for display. The fit excludes the audit tiles.
            preview_images = sample_images
            if image_level:
                preview_images = list(sample_images)
                for j in np.searchsorted(train, views):
                    preview_images[j] = display_target(images[j], sample_meta["image_size"], sigma_px)
            preview(
                mid,
                output_step,
                views,
                train,
                preview_images,
                state.camera,
                sample_k,
                field,
                geo,
                display.fit(state.camera)[0],
                final_step=offset + total if total is not None else -1,
                detail=detail,
            )
            del display
            progress(mid, records)
        if not controller.level and active > 0:
            snapshot(corner, state, meta, seed, train, test, stamps, times)
        if controller.done:
            break
    np.testing.assert_array_equal(state.lidar, initial.lidar)
    torch.save(model._geo_grid_pts.detach().cpu(), root / "density.pending.pt")
    (root / "density.pending.pt").replace(root / "density.pt")
    snapshot(root, state, meta, seed, train, test, stamps, times)


class Source:
    """Keep the training image bank in uint8, convert one frame at a time."""

    def __init__(self, bgr):
        self.bgr = bgr

    @property
    def image(self):
        return torch.from_numpy(self.bgr[:, :, ::-1].copy()).permute(2, 0, 1).float() / 255.0


def evaluate_geometry(root, model):
    from scripts.validate_lidar_density_stage import (
        evaluate_field,
        world_rays,
        heldout_scans,
    )

    hook = json.loads((root / "hook.json").read_text())
    stats = dict(trajectory=trajectory(root))
    with np.load(hook["bank"]) as bank, np.load(root / "rig.npz") as rig:
        held = bank["held"]
        if len(held):
            sensor = ExposureKnots(rig["times"], bank["times"][held]).sample(rig["lidar"])
            audit = world_rays(bank["local"][held], sensor, np.arange(len(held)))
            count = len(held)
        elif hook["dataset"] == "Replica":
            from src.replica_pose_results import pose_errors

            manifest = json.loads((root / "input/easycolor_manifest.json").read_text())
            replica = json.loads((Path(manifest["source"]) / "replica.json").read_text())
            stats["replica_pose_errors"] = pose_errors(root, replica)
            if replica.get("heldout_depth_used"):
                # Only RGB is held out for coloring. No independent depth
                # scans remain for the legacy held-out range statistic.
                return stats
            audit = heldout_scans(replica)
            count = len(replica["heldout_frame_ids"])
        else:
            return stats
    errors, valid = evaluate_field(GeometryRayField(model, far=32.0), audit)
    stats["heldout_range"] = dict(
        scans=count,
        rays=len(valid),
        valid_fraction=float(valid.mean()),
        median_cm=float(100 * np.median(errors[valid])) if valid.any() else None,
        p90_cm=float(100 * np.percentile(errors[valid], 90)) if valid.any() else None,
    )
    return stats


def finish(root, model, train, images, views):
    meta, ids, _ = protocols(root)
    with np.load(root / "rig.npz") as saved:
        np.testing.assert_array_equal(saved["train_ids"], train)
        np.testing.assert_array_equal(
            ids, saved["color_train_ids"] if "color_train_ids" in saved else train
        )
        poses = saved["poses"]
    folder = root / "results"
    clouds = folder / "clouds"
    clouds.mkdir(exist_ok=True, parents=True)
    policy = dict(depth_min=0.5, depth_max=80.0, coloring_max_range=30.0)
    stats = evaluate_geometry(root, model)
    # A failed report can leave a complete PCD. Keep it intact until the
    # new writer (which requires an exclusive path) has finished.
    with TemporaryDirectory(dir=clouds) as work:
        tmp = Path(work)
        reports = build_lidar_colored_clouds(
            tmp,
            meta,
            dict(lidar=poses),
            ids,
            policy,
            lidar_trajectories=dict(lidar=root / "lidar_poses.txt"),
            progress=True,
        )
        (tmp / "lidar.json").write_text(json.dumps(reports["lidar"], indent=2))
        for name in ("lidar.pcd", "lidar.json"):
            (tmp / name).replace(clouds / name)
    stats["lidar_points"] = reports["lidar"]["points"]
    color_ids = set(ids)
    cams = {i: Source(im) for i, im in zip(train, images) if i in color_ids}
    diagnostics = {i: Sight(*meta["image_size"]) for i in views}
    field_report = export_field_colors(
        root,
        model,
        meta,
        ids,
        cams,
        poses,
        policy,
        use_dc=False,
        diagnostic=diagnostics,
    )
    visibility(root / "mid", diagnostics, images, train)
    stats["field_coloring"] = field_report
    field_path = clouds / "field.pcd"
    if not field_path.is_symlink():
        field_path.symlink_to("../../field_coloring/colored.pcd")
    torch.cuda.empty_cache()
    stats["reprojection"] = score_stages(root)
    from src.lidar_coloring import COLORING_PROTOCOL, SCAN_HALF_WINDOW_S

    stats["reprojection"].update(
        coloring_protocol=COLORING_PROTOCOL, source_scan_half_window_seconds=SCAN_HALF_WINDOW_S
    )
    history = json.loads((root / "ba_log.json").read_text())
    coarse = sum(r["phase"] == "corner" for r in history[1:])
    fine = sum(r["phase"] == "detail" for r in history[1:])
    stats["color_ba"] = dict(
        corner_rounds=coarse, detail_rounds=fine, initial_level=history[0]["color_parent_levels"]
    )
    comparison_plots(root, joint=False, refined=True)
    (folder / "metrics.json").write_text(json.dumps(stats, indent=2))
    print("[SVBA] Reprojection", stats["reprojection"]["metrics"])
    (root / "DONE").write_text(
        f"Corner BA {coarse}, "
        + f"SH0 refinement {fine}"
        + ", density coloring and masked reprojection complete\n"
    )
    (root / "final_output_complete.json").write_text(
        json.dumps(
            dict(
                status="complete",
                output_stage="native density-guided coloring and reports",
                native_colored_cloud="field_coloring/colored.pcd",
                field_coloring_protocol=field_report["protocol"],
                metrics="results/metrics.json",
                optimization_rerun=False,
            ),
            indent=2,
        )
        + "\n"
    )


def main(root, *, finalize_only=False, poses_only=False):
    cv2.setNumThreads(1)
    hook = json.loads((root / "hook.json").read_text())
    if hook.get("pipeline") != "corner_ba" or ((root / "DONE").exists() and not finalize_only):
        raise ValueError(root)
    if finalize_only and not (root / "rig.npz").is_file():
        raise ValueError("Final output requires saved optimized poses; refusing to rerun BA")
    meta = json.loads((root / "input/easycolor_manifest.json").read_text())
    train, color_ids, test = pose_and_coloring_indices(len(meta["frames"]), 8)
    if len(train) < 2:
        raise ValueError("Need at least two training frames")
    views = preview_views(train, hook["sequence"], [1, 137, 273])
    (root / "mid").mkdir(exist_ok=True)
    (root / "preview_views.json").write_text(json.dumps(dict(train=views, test=test.tolist())))
    print(
        "[SVBA] Pose frames",
        len(train),
        "color sources",
        len(color_ids),
        "coloring evaluation",
        len(test),
        "preview",
        views,
    )
    model = SparseVoxelModel(cfg.model)
    model.load(str(root / "stage1/checkpoints/density.pt"))
    model.n_samp_per_vox = 3
    model._geo_grid_pts.requires_grad_(False)
    images = [read_image(meta, int(i)) for i in train]
    if not (root / "rig.npz").exists():
        solve(root, hook, model, meta, train, test, images, views)
    torch.cuda.empty_cache()
    if not poses_only:
        finish(root, model, train, images, views)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
