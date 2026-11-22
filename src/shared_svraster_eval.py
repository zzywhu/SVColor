"""Held-out rendering and EasyColor point-cloud reprojection for SVRaster BA."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
import yaml

from src.colored_cloud import (
    CloudRenderer, REPROJECTION_EXCLUSION_SECONDS, build_clouds, masked_psnr, read_image,
)
from src.dataloader.pose_inputs import write_camera_table
from src.shared_svraster_ba import (
    camera_with_pose, grayscale_images, localize_heldout_cameras,
)
from src.sparse_voxel_model import SparseVoxelModel
from src.utils.loss_utils import fast_ssim_loss


ARMS = ('fixed_pose', 'joint_ba')


def load_model(directory, iteration):
    config = yaml.safe_load((directory / 'config.yaml').read_text())
    model = SparseVoxelModel(**config['model'])
    model.load_iteration(str(directory), iteration)
    model.freeze_vox_geo()
    return model


def bgr8(image):
    return image[[2, 1, 0]].permute(1, 2, 0).mul(255).round().to(torch.uint8).cpu().numpy()


def panel(frame, images, names):
    cells = []
    for image, name in zip(images, names):
        thumb = cv2.resize(image, (360, 360), interpolation=cv2.INTER_AREA)
        cell = cv2.copyMakeBorder(thumb, 31, 4, 0, 4, cv2.BORDER_CONSTANT, value=(24, 24, 24))
        cv2.putText(cell, f'{frame:03d} | {name}', (8, 21), cv2.FONT_HERSHEY_SIMPLEX,
                    .53, (243, 243, 243), 1, cv2.LINE_AA)
        cells.append(cell)
    return np.hstack(cells)


def write_image(target, image):
    if not cv2.imwrite(str(target), image):
        raise OSError(f'Cannot write {target}')


def write_rows(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def render_scores(pred, truth):
    psnr = float(-10 * (pred - truth).square().mean().clamp_min(1e-10).log10())
    ssim = float(1 - fast_ssim_loss(pred.contiguous(), truth.contiguous()))
    return psnr, ssim


def score_clouds(renderer, out, meta, poses, test_ids, *, stem,labels=None):
    names = list(poses)
    times = np.asarray([f['timestamp'] for f in meta['frames']])
    k = np.asarray(meta['intrinsics'])
    intrinsics = [k[0, 0], k[1, 1], k[0, 2], k[1, 2]]
    labels_by_name = {'easycolor_initial': 'Initial poses', 'svcolor_fixed_lidar': 'Fixed LiDAR',
                      'candidate': 'Joint BA','voxel_sh':'Voxel SH BA','corner_sh':'Corner SH BA','mixed_sh':'Corner SH0 BA',
                      'legacy_schedule':'Legacy schedule','coupled_schedule':'Coupled schedule'}
    labels_by_name.update(labels or {})
    selected = np.linspace(0, len(test_ids)-1, min(4, len(test_ids)), dtype=int)
    rows, previews = [], []
    for i, frame in enumerate(test_ids):
        gt = read_image(meta, frame)
        first = times.searchsorted(times[frame] - REPROJECTION_EXCLUSION_SECONDS, side='left')
        last = times.searchsorted(times[frame] + REPROJECTION_EXCLUSION_SECONDS, side='right')
        views, masks = zip(*(renderer.render(name, np.r_[poses[name][frame, :3].ravel(), intrinsics], first, last)
                             for name in names))
        common = np.logical_and.reduce(masks)
        n = int(common.sum())
        row = dict(frame=int(frame), common_pixels=n, common_coverage=float(common.mean()))
        labels = ['Ground truth']
        for name, image, mask in zip(names, views, masks):
            own = int(mask.sum())
            row[f'{name}_coverage'] = float(mask.mean())
            row[f'{name}_psnr_common_db'] = float(masked_psnr(gt, image, common, n)) if n > 100 else None
            row[f'{name}_psnr_own_db'] = float(masked_psnr(gt, image, mask, own)) if own > 100 else None
            score = row[f'{name}_psnr_common_db']
            label = labels_by_name.get(name, name)
            labels.append(f'{label} {score:.2f} dB' if score is not None else label)
        if 'svcolor_fixed_lidar' in names:
            j = names.index('svcolor_fixed_lidar')
            pair_mask = masks[j] & masks[-1]
            pair_n = int(pair_mask.sum())
            row['svcolor_pair_coverage'] = float(pair_mask.mean())
            for name, image in ((names[j], views[j]), (names[-1], views[-1])):
                row[f'{name}_psnr_pair_db'] = float(masked_psnr(gt, image, pair_mask, pair_n)) if pair_n > 100 else None
        rows.append(row)
        if i in selected:
            previews.append(panel(int(frame), [gt, *views], labels))
    write_rows(out / f'{stem}_per_frame.csv', rows)
    write_image(out / f'{stem}.jpg', np.vstack(previews))
    valid = [r for r in rows if r[f'{names[0]}_psnr_common_db'] is not None]
    if not valid:
        raise ValueError('Independent colored clouds have insufficient common held-out coverage')
    metrics = {key: float(np.mean([r[key] for r in rows if r[key] is not None]))
               for key in rows[0] if key != 'frame' and any(r[key] is not None for r in rows)}
    return dict(frames=len(rows), common_valid_frames=len(valid), metrics=metrics,
                coloring_frames='Training photos only, independent geometry and RGB per arm',
                common_valid_mask='Intersection of the separate z-buffer supports',
                metric_scope='Image agreement after point-cloud coloring and reprojection; depends on camera pose, LiDAR geometry, visibility, sampling and color transfer. Not independent pose ground truth or a sharpness score.',
                fill_rule='Two iterations of the EasyColor reprojection fill',
                source_exclusion_seconds=REPROJECTION_EXCLUSION_SECONDS)


def evaluate_lidar_reprojections(comparison, meta, train_ids, test_ids, poses, *,
                                 lidar_trajectories=None, stem='reprojection',labels=None):
    """Build, color and reproject a separate EasyColor LiDAR cloud per pose set."""
    source = Path(meta['source']) / 'lidar_poses.txt'
    trajectories = {name: (lidar_trajectories or {}).get(name, source) for name in poses}
    names = list(poses)
    with TemporaryDirectory(prefix='svcolor_lidar_reprojection_') as work:
        work = Path(work)
        counts = build_clouds(work, meta, poses, train_ids, lidar_trajectories=trajectories)
        if any(count == 0 for count in counts.values()):
            raise ValueError(f'No visible LiDAR samples for at least one method: {counts}')
        renderer = CloudRenderer(work, names, *meta['image_size'])
        result = score_clouds(renderer, comparison, meta, poses, test_ids, stem=stem,labels=labels)

    return dict(**result, pipeline='EasyColor body scans, z-buffer coloring, and reprojection',
                query_poses={name: 'initial' if name == 'easycolor_initial' else 'localized'
                             for name in names},
                lidar_trajectories={name: str(path) for name, path in trajectories.items()},
                point_counts=counts)


@torch.no_grad()
def evaluate_pair(out, steps, pack, meta, train_ids, test_ids, initial, final):
    """Localize the held-out cameras on frozen fields and evaluate native views."""
    test = pack.get_test_cameras()
    train = pack.get_train_cameras()
    if len(test) != len(test_ids) or len(train) != len(train_ids):
        raise ValueError('Experimental and official camera splits disagree')
    cameras = [None] * len(initial)
    for indices, group in ((train_ids, train), (test_ids, test)):
        for index, camera in zip(indices, group):
            if camera.image_name != Path(meta['frames'][index]['image']).name:
                raise ValueError('Camera order does not match the pose table')
            cameras[index] = camera
    comparison = out / 'comparison' / 'optimized_poses'
    comparison.mkdir(parents=True, exist_ok=True)
    gray = grayscale_images(cameras)
    views = np.linspace(0, len(test) - 1, min(4, len(test)), dtype=int)
    rows = [{'frame': int(frame)} for frame in test_ids]
    localized, pose_reports = {}, {}
    for arm, training_poses in zip(ARMS, (initial, final)):
        print(f'[LOCALIZE] {arm}', flush=True)
        model = load_model(out / arm, steps)
        poses, pose_reports[arm] = localize_heldout_cameras(
            model, cameras, gray, meta, train_ids, test_ids, initial, training_poses,
        )
        localized[arm] = poses
        write_camera_table(comparison / f'{arm}_poses.txt',
                           [dict(frame, w2c=pose) for frame, pose in zip(meta['frames'], poses)])
        directory = comparison / arm
        directory.mkdir(exist_ok=True)
        for idx, camera, row in zip(test_ids, test, rows):
            pred = model.render(camera_with_pose(camera, poses[idx]))['color']
            row[f'{arm}_psnr_db'], row[f'{arm}_ssim'] = render_scores(pred, camera.image.cuda())
            write_image(directory / f'{row["frame"]:06d}.png', bgr8(pred))
        del model
        torch.cuda.empty_cache()
    del gray
    query_poses = localized['joint_ba']
    fixed_model = load_model(out / 'fixed_pose', steps)
    for idx, camera, row in zip(test_ids, test, rows):
        pred = fixed_model.render(camera_with_pose(camera, query_poses[idx]))['color']
        row['fixed_pose_shared_query_psnr_db'], row['fixed_pose_shared_query_ssim'] = render_scores(
            pred, camera.image.cuda(),
        )
    del fixed_model
    torch.cuda.empty_cache()
    write_rows(comparison / 'render_per_frame.csv', rows)
    render_panels = []
    for i in views:
        row = rows[i]
        idx = row['frame']
        images = [bgr8(test[i].image)] + [cv2.imread(str(comparison / arm / f'{idx:06d}.png')) for arm in ARMS]
        render_panels.append(panel(idx, images, ('Ground truth',
            f'Fixed field / localized {row["fixed_pose_psnr_db"]:.2f} dB',
            f'Joint BA / localized {row["joint_ba_psnr_db"]:.2f} dB')))
    write_image(comparison / 'render.jpg', np.vstack(render_panels))

    reprojection = evaluate_lidar_reprojections(
        comparison, meta, train_ids, test_ids,
        {'easycolor_initial': initial, 'candidate': query_poses}, stem='pose_reprojection',
    )
    rendering = {arm: {metric: float(np.mean([r[f'{arm}_{metric}'] for r in rows]))
                       for metric in ('psnr_db', 'ssim')} for arm in ARMS}
    shared_query = {arm: {metric: float(np.mean([
        row[f'{arm}_shared_query_{metric}'] if arm == 'fixed_pose' else row[f'{arm}_{metric}']
        for row in rows
    ])) for metric in ('psnr_db', 'ssim')} for arm in ARMS}
    summary = dict(steps_per_arm=steps, train_frames=train_ids.tolist(), heldout_frames=test_ids.tolist(),
                   rendering=rendering, rendering_on_joint_queries=shared_query, localization=pose_reports,
                   heldout_rgb_used_for_pose_localization=True,
                   heldout_rgb_used_in_field_training_or_surface_coloring=False,
                   pose_reprojection=reprojection)
    (comparison / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    return summary
