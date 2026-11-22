"""Optimize per-frame Campus_obj poses with frozen depth patches and cross-fit corner SH0."""
from time import perf_counter

import cv2
import numpy as np
import torch
from src.dataloader.pose_inputs import CameraImages
from src.corner_ray_pose import SH0RayField
from src.crossfit_corner_ba import CrossFitPhoto, fit_corners
from src.surface_patch_pose import SurfacePatchPhoto
from src.pose_solver import solve_pose_system


def optimize_poses(meta, initial, model, rounds=64):
    cv2.setNumThreads(2)
    model.active_sh_degree = 0
    field = SH0RayField(model)
    density = model._geo_grid_pts.detach().clone()
    images = CameraImages(meta, field.keys.device)
    if np.any(meta["distortion"]):
        raise ValueError("Rectified observations required")
    report = dict(
        frames=len(initial),
        seed=3721,
        warmup=0,
        rounds=rounds,
        steps_per_round=4,
        color_rays=1536,
        photo_rays=128,
        color_epochs=3,
        position_sigma_m=0.35,
        rotation_sigma_rad=0.09,
        track_observations=0,
        history=[],
    )
    ids = np.arange(len(initial))
    poses = initial.copy()
    started = perf_counter()
    for stage in range(rounds):
        sigma = 1.3 if stage < 16 else 0.8
        if stage in (0, 16):
            gray = (
                torch.from_numpy(
                    np.stack(
                        [
                            cv2.GaussianBlur(
                                cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), (0, 0), sigma
                            )
                            for im in images.images
                        ]
                    )
                ).to(field.keys.device, dtype=torch.float32)
                / 255
            )
        patch = SurfacePatchPhoto(
            field, gray, poses, images.k, np.random.default_rng(3721 + stage)
        )
        colors = [
            fit_corners(
                field,
                images,
                poses,
                ids[ids % 2 != fold],
                1536,
                3,
                3721 + stage * 11 + fold,
            )
            for fold in range(2)
        ]
        photo = CrossFitPhoto(field, images, poses, colors, 128, 3721 + 100 + stage)
        poses, steps = solve_pose_system(poses, initial, patch, photo, steps=4)
        if not np.isfinite(poses).all():
            raise FloatingPointError("Invalid camera pose")
        report["history"].append(
            dict(stage=stage + 1, patches=patch.patch_count, steps=steps)
        )
        print(
            "completed",
            stage + 1,
            "patches",
            patch.patch_count,
            "elapsed",
            round(perf_counter() - started, 1),
            flush=True,
        )
    report["seconds"] = perf_counter() - started
    report["density_unchanged"] = torch.equal(density, model._geo_grid_pts)
    if not report["density_unchanged"]:
        raise RuntimeError("Density changed during pose optimization")
    return poses, report
