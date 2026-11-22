"""Independently validate dense LiDAR-only SVRaster geometry on Campus_obj."""
import argparse
from datetime import datetime
import gc
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from zoneinfo import ZoneInfo

os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import torch
import yaml
from scipy.spatial import cKDTree

from src.cameras import Camera
from src.corner_ray_pose import SH0RayField
from src.dataloader.lidar_rays import load_lidar_rays
from src.dataloader.pose_inputs import camera_table
from src.dataloader.reader_easycolor import capture_metadata
from src.lidar_field import initialize_surface_leaves
from src.lidar_geometry import EpochRaySampler, GeometryRayField, scan_plane_labels, geometry_loss, depth_normal_consistency
from src.lidar_pose_ba import ray_surfaces
from src.shared_svraster_eval import bgr8, load_model, panel, write_image, write_rows
from src.sparse_voxel_model import SparseVoxelModel
from scripts.compare_geometry_runs import lidar_normals


def save_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def freeze_appearance(model):
    model._sh0.requires_grad_(False)
    model._shs.requires_grad_(False)
    model._subdiv_p.requires_grad_(False)
    model.active_sh_degree = 0


def preview_cameras(meta):
    width, height = meta['image_size']
    k = np.asarray(meta['intrinsics'])
    ids = np.arange(0, len(meta['frames']), 8)
    ids = ids[np.linspace(0, len(ids) - 1, 4, dtype=int)]
    cameras = []
    for index in ids:
        frame = meta['frames'][index]
        image = cv2.imread(frame['image'])
        if image is None or image.shape[:2] != (height, width):
            raise ValueError('Expected the unchanged native-resolution query image')
        camera = Camera(str(index), np.asarray(frame['w2c']), 2 * np.arctan(width / (2*k[0, 0])),
                        2 * np.arctan(height / (2*k[1, 1])), k[0, 2]/width, k[1, 2]/height,
                        image=torch.from_numpy(image[..., ::-1].copy()).permute(2, 0, 1).float()/255)
        cameras.append(camera)
    return ids, cameras


@torch.no_grad()
def geometry_views(model, cameras):
    views = []
    for camera in cameras:
        pkg = model.render(camera, ss=1., color_mode='dontcare', output_depth=True, output_normal=True, output_T=True)
        depth = pkg['depth'][2]
        valid = (pkg['T'][0] < .5) & (depth > 0) & (depth < 30)
        d8 = (depth.clamp(.5, 30).div(.5).log() / np.log(60) * 255).byte().cpu().numpy()
        colored = cv2.applyColorMap(d8, cv2.COLORMAP_TURBO)
        colored[~valid.cpu().numpy()] = 0
        normal = torch.nn.functional.normalize(pkg['normal'], dim=0)
        derived = camera.depth2normal(torch.where(valid, depth, 0.))
        interior = torch.zeros_like(valid)
        interior[1:-1, 1:-1] = (valid[1:-1, 1:-1] & valid[:-2, 1:-1] & valid[2:, 1:-1] &
                                valid[1:-1, :-2] & valid[1:-1, 2:])
        normal = torch.where(valid, normal * .5 + .5, 0.)
        derived = torch.where(interior, derived * .5 + .5, 0.)
        views.append((colored, bgr8(normal), bgr8(derived)))
    return views


@torch.no_grad()
def preview(directory, model, cameras, iteration):
    directory.mkdir(exist_ok=True)
    rows = [np.hstack([bgr8(camera.image), *views])
            for camera, views in zip(cameras, geometry_views(model, cameras))]
    write_image(directory / f'{iteration:06d}.jpg', np.vstack(rows))


@torch.no_grad()
def refine(model, hits, max_voxels):
    """Use official trilinear subdivision on leaves supported by training returns."""
    field = GeometryRayField(model)
    counts = torch.zeros(model.num_voxels, device='cuda', dtype=torch.long)
    for chunk in hits.split(131072):
        ids = field.lookup(chunk)
        ids = ids[ids >= 0]
        counts += torch.bincount(ids, minlength=model.num_voxels)
    mask = counts > 0
    capacity = max(0, (max_voxels - model.num_voxels) // 7)
    if int(mask.sum()) > capacity:
        selected = counts.argsort(descending=True)[:capacity]
        mask.zero_()
        mask[selected] = counts[selected] > 0
    before = model.num_voxels
    del field, counts
    model.subdividing(mask)
    freeze_appearance(model)
    return dict(before=before, after=model.num_voxels, subdivided=int(mask.sum()),
                criterion='Training measured-hit support; official trilinear parameter inheritance')


@torch.no_grad()
def prune_unsupported(model, points, margin=.02):
    """Conservative removal of cells beyond all training returns and their band."""
    if not np.isfinite(margin) or margin < 0:
        raise ValueError('Support margin must be finite and nonnegative')
    tree = cKDTree(points)
    centers = model.vox_center.cpu().numpy()
    radius = .5 * np.sqrt(3) * model.vox_size.cpu().numpy().flatten() + margin
    remove = np.zeros(model.num_voxels, bool)
    for begin in range(0, len(centers), 131072):
        end = min(begin + 131072, len(centers))
        distance, _ = tree.query(centers[begin:end], workers=4)
        remove[begin:end] = distance > radius[begin:end] + 1e-6
    before = model.num_voxels
    if remove.all():
        raise ValueError('Support pruning would remove the entire scene')
    model.pruning(torch.from_numpy(remove).cuda())
    freeze_appearance(model)
    return dict(before=before, after=model.num_voxels, removed=int(remove.sum()), margin_m=margin,
                rule=f'Nearest training return farther than half the voxel diagonal plus {margin:g} m',
                heldout_used=False)


@torch.inference_mode()
def audit_render_support(model, cameras, tree):
    """Distance to training returns is a support diagnostic, not ground truth."""
    rows, images = [], []
    for camera in cameras:
        pkg = model.render(camera, ss=1., output_depth=True, output_T=True)
        z = pkg['depth'][2]
        valid = ((pkg['T'][0] < .5) & (z > 0) & (z < 30)).cpu().numpy()
        y, x = np.nonzero(valid)
        fx = camera.image_width/(2*camera.tanfovx)
        fy = camera.image_height/(2*camera.tanfovy)
        directions = np.column_stack(((x+.5-camera.cx)/fx, (y+.5-camera.cy)/fy, np.ones(len(x))))
        pose = camera.c2w.cpu().numpy()
        points = (directions*z.cpu().numpy()[valid, None]) @ pose[:3, :3].T + pose[:3, 3]
        distance, _ = tree.query(points, workers=4)
        unsupported = np.zeros_like(valid)
        unsupported[y, x] = distance > .1
        count, labels, stats, _ = cv2.connectedComponentsWithStats(valid.astype(np.uint8), 8)
        islands = np.zeros_like(valid)
        largest = 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax()) if count > 1 else -1
        island_count = 0
        for label in range(1, count):
            if label != largest and stats[label, cv2.CC_STAT_AREA] >= 8:
                islands |= labels == label
                island_count += 1
        image = bgr8(camera.image)
        image[~valid] //= 3
        image[islands] = (0, 210, 255)
        image[unsupported] = (0, 0, 255)
        rows.append(dict(frame=int(camera.image_name), rendered_pixels=int(valid.sum()),
                         unsupported_pixels=int(unsupported.sum()),
                         unsupported_fraction=float(unsupported.sum()/max(1, valid.sum())),
                         disconnected_components=island_count,
                         island_pixels=int(islands.sum()), unsupported_island_pixels=int((islands & unsupported).sum())))
        images.append(image)
    return rows, images


@torch.inference_mode()
def evaluate(out, meta, roots, iterations, config, query_ids, cameras):
    comparison = out / 'comparison'
    comparison.mkdir(exist_ok=True)
    measured = load_lidar_rays(meta, config.evaluation_rays, split='test', max_scans=32, seed=1289)
    truth_normals, truth_support = lidar_normals(meta, measured)
    depth, normal, support, views = {}, {}, {}, {}
    support_rows, support_images = {}, {}
    train_tree = None
    if getattr(config, 'ablation', 'normal') == 'consistency':
        training = load_lidar_rays(meta, None, max_scans=config.max_train_scans, seed=3721)
        train_tree = cKDTree(training.origins + training.directions*training.ranges[:, None])
        del training
    for name, folder in roots.items():
        model = load_model(folder, iterations[name])
        field = SH0RayField(model, near=.02, far=40.)
        depth[name], normal[name], support[name] = ray_surfaces(field, measured.origins, measured.directions)
        views[name] = geometry_views(model, cameras)
        if train_tree is not None and name != 'Untrained':
            support_rows[name], support_images[name] = audit_render_support(model, cameras, train_tree)
        del field, model
        gc.collect()
        torch.cuda.empty_cache()
    # The transparent initial density is reported separately and cannot define common support.
    scored = [name for name in roots if name != 'Untrained']
    common = np.logical_and.reduce([support[name] for name in scored])
    common_normals = common & truth_support
    if common.sum() < 100 or common_normals.sum() < 100:
        raise ValueError('Insufficient common held-out geometry support')
    metrics, rows = {}, []
    for name in roots:
        error = np.abs(depth[name] - measured.ranges)
        angle = np.rad2deg(np.arccos(np.abs((normal[name] * truth_normals).sum(1)).clip(0, 1)))
        own = support[name]
        own_normals = own & truth_support
        metrics[name] = dict(coverage=float(own.mean()),
            own_median_range_error_m=float(np.median(error[own])) if own.any() else None,
            own_median_normal_error_deg=float(np.median(angle[own_normals])) if own_normals.any() else None,
            common_median_range_error_m=float(np.median(error[common])) if name in scored else None,
            common_mean_range_error_m=float(error[common].mean()) if name in scored else None,
            common_within_5cm=float((error[common] < .05).mean()) if name in scored else None,
            common_within_15cm=float((error[common] < .15).mean()) if name in scored else None,
            common_median_normal_error_deg=float(np.median(angle[common_normals])) if name in scored else None)
    for index in range(len(measured.ranges)):
        row = dict(scan=measured.scan_names[measured.ray_scan_ids[index]], range_m=float(measured.ranges[index]),
                   common=bool(common[index]), planar=bool(truth_support[index]))
        for name in roots:
            row[name + '_supported'] = bool(support[name][index])
            row[name + '_range_m'] = float(depth[name][index])
            row[name + '_normal_error_deg'] = float(np.rad2deg(np.arccos(np.clip(
                abs((normal[name][index] * truth_normals[index]).sum()), 0, 1))))
        rows.append(row)
    write_rows(comparison / 'lidar_per_ray.csv', rows)
    for channel, name in enumerate(('depth', 'normal', 'median_normal')):
        panels = [panel(int(index), [bgr8(camera.image)] + [views[key][j][channel] for key in roots],
                        ['Query RGB (display only)'] + list(roots))
                  for j, (index, camera) in enumerate(zip(query_ids, cameras))]
        write_image(comparison / f'{name}.jpg', np.vstack(panels))
    strata = {}
    for label, selected in dict(ground=np.abs(truth_normals[:, 2]) > .9,
                               vertical=np.abs(truth_normals[:, 2]) < .2).items():
        mask = common_normals & selected
        strata[label] = dict(rays=int(mask.sum()), methods={})
        for name in scored:
            angle = np.rad2deg(np.arccos(np.abs((normal[name] * truth_normals).sum(1)).clip(0, 1)))
            strata[label]['methods'][name] = dict(
                median_range_error_m=float(np.median(np.abs(depth[name][mask] - measured.ranges[mask]))) if mask.any() else None,
                median_normal_error_deg=float(np.median(angle[mask])) if mask.any() else None)
    report = dict(metrics=metrics, strata=strata, heldout_scans=len(measured.scan_names), rays=len(measured.ranges),
                  common_rays=int(common.sum()), common_normals=int(common_normals.sum()),
                  evaluation='Disjoint held-out scans, the same 32 scans and seed as previous geometry experiments',
                  support_definition='Opacity >0.8, concentrated range distribution, nonzero density-gradient normal and nongrazing incidence; same ray_surfaces filter for all models',
                  reference=('JointReference is an existing RGB+LiDAR field with a different training budget and layout; contextual reference only'
                             if 'JointReference' in roots else None),
                  images='RGB images are loaded for display only, no image or camera-pose losses',
                  visualization='Native camera renderer; log camera-Z depth 0.5-30 m, world-space normals')
    save_json(comparison / 'summary.json', report)
    if support_rows:
        report['render_support'] = dict(methods=support_rows, threshold_m=.1,
            interpretation='Red: rendered surface >10 cm from every training return; yellow: separate image component >=8 pixels. These are support proxies, not semantic noise labels.')
        panels = [panel(int(frame), [bgr8(camera.image)] + [images[j] for images in support_images.values()],
                        ['Query RGB'] + list(support_images))
                  for j, (frame, camera) in enumerate(zip(query_ids, cameras))]
        write_image(comparison/'support.jpg', np.vstack(panels))
        save_json(comparison/'summary.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, help='Reuse an input manifest for matched query cameras')
    parser.add_argument('--capture-root', type=Path, default=Path('/media/zzy/T7/SLAM_DATASET/EasyColor-Dataset/r3lio'))
    parser.add_argument('--sequence', default='Campus_obj')
    parser.add_argument('--calibration', type=Path, default=ROOT/'cfg/easycolor_r3lio_calibration.yaml')
    parser.add_argument('--initial-pose', type=Path, help='Query cameras only; default pose/pose_init.txt')
    parser.add_argument('--reference', type=Path, help='Optional completed joint_ba directory, used for evaluation only')
    parser.add_argument('--reference-iteration', type=int, default=30000)
    parser.add_argument('--evaluate-only', type=Path, help='Re-evaluate a completed experiment without training')
    parser.add_argument('--prune-only', type=Path, help='Add support-pruned variants to a completed run, without training')
    parser.add_argument('--prune-margins', type=float, nargs='+', default=[.02], help='Extra support margin in metres; smaller means stronger pruning (default: 0.02)')
    parser.add_argument('--levels', type=int, nargs='+', default=[8, 9, 10, 11])
    parser.add_argument('--steps-per-level', type=int, default=1500)
    parser.add_argument('--batch', type=int, default=8192)
    parser.add_argument('--max-voxels', type=int, default=10000000)
    parser.add_argument('--max-train-scans', type=int)
    parser.add_argument('--evaluation-rays', type=int, default=512)
    parser.add_argument('--ablation', choices=('normal', 'consistency'), default='consistency')
    parser.add_argument('--consistency-weight', type=float, default=.1)
    parser.add_argument('--consistency-every', type=int, default=4)
    parser.add_argument('--consistency-patches', type=int, default=256)
    parser.add_argument('--prune-unsupported', action='store_true', help='Evaluate a separate support-pruned copy')
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    if (any(not np.isfinite(v) or v < 0 or abs(v*1000-round(v*1000)) > 1e-6 for v in args.prune_margins) or
            len(set(args.prune_margins)) != len(args.prune_margins)):
        parser.error('Prune margins must be distinct nonnegative whole millimetres')
    if args.evaluate_only and args.prune_only:
        parser.error('Choose evaluation or pruning, not both')
    if args.prune_only:
        out = args.prune_only.resolve()
        report = json.loads((out/'run.json').read_text())
        if report['status'] != 'complete':
            raise ValueError('Expected a completed experiment')
        meta = json.loads((out/'input_manifest.json').read_text())
        options = argparse.Namespace(**report['settings'])
        training = load_lidar_rays(meta, None, max_scans=options.max_train_scans, seed=3721)
        hits = training.origins + training.directions*training.ranges[:, None]
        source_name = 'Consistency' if 'Consistency' in report['arms'] else 'RangeNormal'
        source_iteration = report['arms'][source_name]['updates']
        config = yaml.safe_load((out/source_name/'config.yaml').read_text())
        for margin in args.prune_margins:
            name = source_name+'Pruned'+f'{round(margin*1000)}mm'
            folder = out/name
            folder.mkdir()
            (folder/'config.yaml').write_text(yaml.safe_dump(config))
            model = SparseVoxelModel(**config['model'])
            model.load_iteration(str(out/source_name), source_iteration)
            started = perf_counter()
            pruning = prune_unsupported(model, hits, margin)
            model.save_iteration(str(folder), source_iteration)
            report['arms'][name] = dict(status='complete', updates=source_iteration, derived_from=source_name,
                additional_training_updates=0, pruning=pruning, appearance_unchanged=True,
                seconds=perf_counter()-started)
            print(name, pruning, flush=True)
            save_json(out/'run.json', report)
            del model
            gc.collect()
            torch.cuda.empty_cache()
        report.setdefault('postprocessing', []).append(dict(command='prune-only', margins_m=args.prune_margins,
                                                            source=source_name, additional_training_updates=0))
        roots, iterations = dict(Untrained=out/'initial'), dict(Untrained=0)
        if options.reference:
            roots['JointReference'], iterations['JointReference'] = Path(options.reference), getattr(options, 'reference_iteration', 30000)
        for name, arm in report['arms'].items():
            roots[name], iterations[name] = out/name, arm['updates']
        query_ids, cameras = preview_cameras(meta)
        report['metrics'] = evaluate(out, meta, roots, iterations, options, query_ids, cameras)
        save_json(out/'run.json', report)
        print(json.dumps(report['metrics'], indent=2), flush=True)
        return
    if args.evaluate_only:
        out = args.evaluate_only.resolve()
        report = json.loads((out/'run.json').read_text())
        if report['status'] != 'complete':
            raise ValueError('Expected a completed experiment')
        meta = json.loads((out/'input_manifest.json').read_text())
        options = argparse.Namespace(**report['settings'])
        roots, iterations = dict(Untrained=out/'initial'), dict(Untrained=0)
        if options.reference:
            roots['JointReference'] = Path(options.reference)
            iterations['JointReference'] = getattr(options, 'reference_iteration', 30000)
        for name, arm in report['arms'].items():
            roots[name], iterations[name] = out/name, arm['updates']
        query_ids, cameras = preview_cameras(meta)
        report['metrics'] = evaluate(out, meta, roots, iterations, options, query_ids, cameras)
        save_json(out/'run.json', report)
        print(json.dumps(report['metrics'], indent=2), flush=True)
        return
    if (args.steps_per_level <= 0 or args.batch <= 0 or args.evaluation_rays <= 0 or
            not np.isfinite(args.consistency_weight) or args.consistency_weight <= 0 or
            args.consistency_every <= 0 or args.consistency_patches <= 0 or
            args.levels != list(range(args.levels[0], args.levels[-1]+1)) or
            not 1 <= args.levels[0] <= args.levels[-1] <= 19):
        parser.error('Expected positive budgets and consecutive octree levels')
    if args.manifest:
        meta = json.loads(args.manifest.read_text())
    else:
        source = args.capture_root/args.sequence
        meta = capture_metadata(source, args.calibration)
        pose_path = args.initial_pose or source/'pose/pose_init.txt'
        poses = camera_table(pose_path, meta['frames'])
        meta['frames'] = [dict(frame, w2c=pose.tolist()) for frame, pose in zip(meta['frames'], poses)]
        meta['camera_pose_source'] = str(pose_path)
    out = args.output_dir or ROOT/'output/EasyColor'/Path(meta['source']).name/datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')
    out.mkdir(parents=True, exist_ok=False)
    (out/'input_manifest.json').write_text(json.dumps(meta, indent=2)+'\n')
    report = dict(status='running', experiment='Independent dense LiDAR-only geometry',
                  settings={k:str(v) if isinstance(v, Path) else v for k,v in vars(args).items()},
                  pose_optimization=False, sh_optimization=False, image_losses=False, initialization='Training LiDAR only, no learned checkpoint',
                  seed=3721, arms={})
    started = perf_counter()
    save_json(out/'run.json', report)
    print(f'Output: {out}', flush=True)
    try:
        rays = load_lidar_rays(meta, None, max_scans=args.max_train_scans, seed=3721)
        test = load_lidar_rays(meta, args.evaluation_rays, split='test', max_scans=32, seed=1289)
        assert not set(rays.scan_names).intersection(test.scan_names)
        hits = rays.origins + rays.directions*rays.ranges[:, None]
        normals, reliable, plane_report = scan_plane_labels(hits, rays.ray_scan_ids)
        reliable &= np.abs((normals*rays.directions).sum(1)) > .3
        if reliable.mean() < .01:
            raise ValueError('Fewer than 1% of training returns support reliable normals; do not run a nominal normal ablation')
        report['training_data'] = dict(scans=len(rays.scan_names), rays=len(rays.ranges),
            reliable_normals=int(reliable.sum()), heldout_scan_overlap=0, plane_fit=plane_report,
            sampling='Every valid training return, shuffled epochs without replacement')
        print(report['training_data'], flush=True)
        origins, directions, ranges, targets, confidence, world = [torch.from_numpy(np.ascontiguousarray(v)).cuda()
            for v in (rays.origins, rays.directions, rays.ranges, normals, reliable, hits)]
        model_options = dict(n_samp_per_vox=3, sh_degree=3, ss=1., black_background=True)
        model = SparseVoxelModel(**model_options)
        initialize_surface_leaves(model, rays, args.levels[0])
        if model.num_voxels > args.max_voxels:
            raise ValueError('Initial topology exceeds the voxel budget')
        freeze_appearance(model)
        initial = out/'initial'
        initial.mkdir()
        config = dict(model=model_options)
        (initial/'config.yaml').write_text(yaml.safe_dump(config))
        model.save_iteration(str(initial), 0)
        report['initial_geometry'] = dict(voxels=model.num_voxels, cell_size_m=model.scene_extent.item()/(2**args.levels[0]))
        del model
        gc.collect()
        torch.cuda.empty_cache()
        query_ids, cameras = preview_cameras(meta)
        roots, iterations = dict(Untrained=initial), dict(Untrained=0)
        if args.reference:
            roots['JointReference'], iterations['JointReference'] = args.reference, args.reference_iteration
        arms = (('Range', 0., 0.), ('RangeNormal', .1, 0.)) if args.ablation == 'normal' else (
            ('RangeNormal', .1, 0.), ('Consistency', .1, args.consistency_weight))
        for name, weight, consistency_weight in arms:
            folder = out/name
            folder.mkdir()
            (folder/'config.yaml').write_text(yaml.safe_dump(config))
            model = SparseVoxelModel(**model_options)
            model.load_iteration(str(initial), 0)
            freeze_appearance(model)
            sampler = EpochRaySampler(len(ranges))
            patch_generator = torch.Generator(device='cuda').manual_seed(28301)
            arm = dict(status='running', normal_weight=weight, consistency_weight=consistency_weight,
                       consistency_every=args.consistency_every, consistency_patches=args.consistency_patches, stages=[])
            report['arms'][name] = arm
            save_json(out/'run.json', report)
            arm_started = perf_counter()
            step = 0
            for stage, level in enumerate(args.levels):
                if stage:
                    adaptation = refine(model, world, args.max_voxels)
                    print(name, 'subdivide', adaptation, flush=True)
                else:
                    adaptation = None
                field = GeometryRayField(model, far=40.)
                optimizer = torch.optim.Adam([model._geo_grid_pts], lr=.08/(1+.5*stage))
                band = max(.05, min(.15, .6*model.scene_extent.item()/(2**level)))
                stage_record = dict(level=level, voxels=model.num_voxels, corners=model.num_grid_pts,
                    half_band_m=band, cell_size_m=model.scene_extent.item()/(2**level), adaptation=adaptation,
                    optimizer='Fresh density-only Adam at each level; density inherited by official subdivision')
                arm['stages'].append(stage_record)
                save_json(out/'run.json', report)
                for local in range(1, args.steps_per_level+1):
                    step += 1
                    ids = sampler.sample(args.batch)
                    package = field.integrate(origins[ids], directions[ids], ranges[ids], band)
                    loss, metrics = geometry_loss(package, ranges[ids], targets[ids], confidence[ids], band,
                                                  weight if step > min(300, args.steps_per_level//2) else 0.)
                    metrics.update(depth_normal_loss=0., consistency_patches=0)
                    if consistency_weight and step % args.consistency_every == 0:
                        warmup = min(300, args.steps_per_level//2)
                        ramp = max(0., min(1., (step-warmup)/max(1, warmup)))
                        if ramp:
                            term, info = depth_normal_consistency(field, origins[ids], directions[ids], ranges[ids],
                                package, confidence[ids], patch_generator, args.consistency_patches)
                            loss = loss + consistency_weight * args.consistency_every * ramp * term
                            metrics.update(info)
                            del term
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                    if local == 1 or step % 100 == 0 or local == args.steps_per_level:
                        if not torch.isfinite(loss):
                            raise FloatingPointError('LiDAR geometry training diverged')
                        record = dict(step=step, level=level, loss=float(loss.detach()),
                                      seconds=perf_counter()-arm_started, visited=sampler.visits, **metrics)
                        with (folder/'training.jsonl').open('a') as stream:
                            stream.write(json.dumps(record)+'\n')
                        print(name, record, flush=True)
                    if step % 1000 == 0:
                        preview(folder/'mid', model, cameras, step)
                    del package, loss
                del field, optimizer
            assert model._sh0.grad is None and model._shs.grad is None
            assert torch.count_nonzero(model._sh0) == 0 and torch.count_nonzero(model._shs) == 0
            model.save_iteration(str(folder), step)
            preview(folder/'mid', model, cameras, step)
            arm.update(status='complete', seconds=perf_counter()-arm_started, updates=step, visits=sampler.visits,
                       distinct_measured_returns_seen=min(sampler.visits, len(ranges)), appearance_unchanged=True)
            roots[name], iterations[name] = folder, step
            del model, sampler
            gc.collect()
            torch.cuda.empty_cache()
            save_json(out/'run.json', report)
        if args.prune_unsupported:
            source_name = 'Consistency' if args.ablation == 'consistency' else 'RangeNormal'
            for margin in args.prune_margins:
                name = source_name+'Pruned'+f'{round(margin*1000)}mm'
                folder = out/name
                folder.mkdir()
                (folder/'config.yaml').write_text(yaml.safe_dump(config))
                model = SparseVoxelModel(**model_options)
                model.load_iteration(str(out/source_name), iterations[source_name])
                pruning = prune_unsupported(model, hits, margin)
                model.save_iteration(str(folder), iterations[source_name])
                preview(folder/'mid', model, cameras, iterations[source_name])
                roots[name], iterations[name] = folder, iterations[source_name]
                report['arms'][name] = dict(status='complete', updates=iterations[source_name],
                    derived_from=source_name, additional_training_updates=0, pruning=pruning, appearance_unchanged=True)
                print(name, pruning, flush=True)
                del model
                gc.collect()
                torch.cuda.empty_cache()
                save_json(out/'run.json', report)
        report['metrics'] = evaluate(out, meta, roots, iterations, args, query_ids, cameras)
        report['status'] = 'complete'
    except BaseException as error:
        report.update(status='failed', error=str(error))
        raise
    finally:
        report['seconds'] = perf_counter()-started
        save_json(out/'run.json', report)


if __name__ == '__main__':
    main()
