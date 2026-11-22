"""Evaluate held-out SVRaster renders, LiDAR ranges and EasyColor reprojections."""
from pathlib import Path
import json

import numpy as np
import torch

from src.corner_ray_pose import SH0RayField
from src.dataloader.lidar_rays import load_lidar_rays
from src.dataloader.pose_inputs import camera_table, write_camera_table
from src.lidar_pose_ba import load_corrected_rays, ray_surfaces
from src.shared_svraster_ba import camera_with_pose, grayscale_images, localize_heldout_cameras
from src.shared_svraster_eval import (
    bgr8, evaluate_lidar_reprojections, load_model, render_scores, write_image, write_rows,
)


def compare_lidar_ranges(arms, rays):
    valid = np.logical_and.reduce([value[1] for value in arms.values()])
    overlap = int(valid.sum())
    result = dict(rays=len(rays.ranges), scans=len(rays.scan_names), common_confident_rays=overlap)
    for name, (depth, support) in arms.items():
        error = depth - rays.ranges
        result[name] = dict(confident_fraction=float(support.mean()),
                            median_absolute_error_m=float(np.median(np.abs(error[valid]))) if overlap else None,
                            mean_absolute_error_m=float(np.abs(error[valid]).mean()) if overlap else None,
                            within_15cm=float((np.abs(error[valid]) <= .15).mean()) if overlap else None)
    return result


@torch.no_grad()
def evaluate_systems(out, reference, steps, pack, meta, train_ids, test_ids, initial, final, *, lidar_trajectory=None):
    """Three independent clouds, held-out RGB rendering, and held-out LiDAR ranges."""
    comparison = out / 'comparison' / 'easycolor_reprojection'
    comparison.mkdir(parents=True, exist_ok=True)
    train, test = pack.get_train_cameras(), pack.get_test_cameras()
    all_cameras = [None] * len(initial)
    for ids, cameras in ((train_ids, train), (test_ids, test)):
        if len(ids) != len(cameras):
            raise ValueError('Official data pack differs from the comparison split')
        for index, camera in zip(ids, cameras):
            if camera.image_name != Path(meta['frames'][index]['image']).name:
                raise ValueError('Camera order differs from the pose table')
            all_cameras[index] = camera
    gray = grayscale_images(all_cameras)
    measured = load_lidar_rays(meta, 512, split='test', max_scans=32, seed=1289)
    arms = {'candidate': dict(root=out, poses=final)}
    if reference is not None:
        report = json.loads((reference / 'run.json').read_text())
        if report.get('lidar_trajectory') != 'fixed':
            raise ValueError('Expected the previous fixed-LiDAR SVColor comparison')
        ref_meta = json.loads((Path(report['prepared']) / 'easycolor.json').read_text())
        if (ref_meta['intrinsics'] != meta['intrinsics'] or ref_meta['frames'] != meta['frames'] or
                ref_meta['trajectory_sha256'] != meta['trajectory_sha256']):
            raise ValueError('Reference images, initial poses or LiDAR trajectory do not match')
        ref_eval = Path(report['evaluation_path'])
        detail = json.loads((ref_eval / 'summary.json').read_text())
        if detail['train_frames'] != train_ids.tolist() or detail['heldout_frames'] != test_ids.tolist():
            raise ValueError('Reference holdout split does not match')
        ref_pose_path = ref_eval / 'joint_ba_poses.txt'
        if not ref_pose_path.is_file():
            ref_pose_path = ref_eval / 'camera_poses.txt'
        ref_poses = camera_table(ref_pose_path, meta['frames'])
        arms = {'svcolor_fixed_lidar': dict(root=reference, poses=ref_poses), **arms}
    range_values, localization = {}, {}
    initial_range_check = None
    render_rows = [{'frame': int(frame)} for frame in test_ids]
    key_path = out / 'joint_ba' / 'lidar_keyframes.npz'
    if lidar_trajectory is not None:
        if not lidar_trajectory.is_file() or not key_path.is_file():
            raise FileNotFoundError('Joint LiDAR evaluation requires the optimized trajectory and keyframes')
    for name, arm in arms.items():
        model = load_model(arm['root'] / 'joint_ba', steps)
        poses = arm['poses']
        if name == 'candidate':
            poses, localization = localize_heldout_cameras(
                model, all_cameras, gray, meta, train_ids, test_ids, initial, poses,
            )
            arm['poses'] = poses
            write_camera_table(comparison / 'camera_poses.txt',
                               [dict(frame, w2c=p) for frame, p in zip(meta['frames'], poses)])
        folder = comparison / name
        folder.mkdir(exist_ok=True)
        for frame, cam, row in zip(test_ids, test, render_rows):
            rgb = model.render(camera_with_pose(cam, poses[frame]))['color']
            row[f'{name}_psnr_db'], row[f'{name}_ssim'] = render_scores(rgb, cam.image.cuda())
            write_image(folder / f'{frame:06d}.png', bgr8(rgb))
        field = SH0RayField(model, near=.02, far=40.)
        corrected = load_corrected_rays(measured, key_path) if name == 'candidate' and lidar_trajectory else measured
        depths, _, support = ray_surfaces(field, corrected.origins, corrected.directions)
        range_values[name] = (depths, support)
        if name == 'candidate' and lidar_trajectory:
            before, _, before_support = ray_surfaces(field, measured.origins, measured.directions)
            initial_range_check = compare_lidar_ranges(
                {'initial_trajectory': (before, before_support), 'optimized_trajectory': (depths, support)}, measured,
            )
        del field, model
        torch.cuda.empty_cache()
    poses = {'easycolor_initial': initial, **{name: arm['poses'] for name, arm in arms.items()}}
    trajectories = {'candidate': lidar_trajectory} if lidar_trajectory is not None else None
    report = evaluate_lidar_reprojections(comparison, meta, train_ids, test_ids, poses,
                                         lidar_trajectories=trajectories)
    write_rows(comparison / 'render_per_frame.csv', render_rows)
    rendering = {name: {k: float(np.mean([r[f'{name}_{k}'] for r in render_rows]))
                        for k in ('psnr_db', 'ssim')} for name in arms}
    summary = dict(rendering=rendering, pose_reprojection=report,
                   independent_lidar=compare_lidar_ranges(range_values, measured),
                   lidar_trajectory_on_candidate_field=initial_range_check,
                   localization=localization, reference_run=str(reference) if reference else None,
                   train_frames=train_ids.tolist(), heldout_frames=test_ids.tolist(),
                   heldout_rgb_used_in_field_training_or_coloring=False)
    (comparison / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    return summary
