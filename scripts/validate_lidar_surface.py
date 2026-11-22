"""Continue one checkpoint with fixed cameras to compare LiDAR surface constraints."""
import argparse
from datetime import datetime
from functools import partial
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace
from zoneinfo import ZoneInfo

os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import torch
import yaml
from svraster_cuda.meta import MAX_NUM_LEVELS

from src.config import cfg
from src.dataloader.data_pack import DataPack
from src.dataloader.lidar_rays import load_lidar_rays
from src.dataloader.pose_inputs import write_camera_table
from src.dataloader.reader_easycolor import capture_metadata
from src.geometry_regularization import GeometrySettings
from src.lidar_field import LidarRayField
from src.lidar_octree import trace_intervals
from src.lidar_pose_ba import normal_at, ray_surfaces
from src.lidar_ray_loss import first_return_nll
from src.lidar_surface import training_surface_observations
from src.corner_ray_pose import SH0RayField
from src.shared_svraster_ba import BASettings, SharedFieldBA, camera_with_pose, prepare_ba_input, write_training_preview
from src.shared_svraster_eval import bgr8, load_model, panel, render_scores, write_image, write_rows
from src.utils.system_utils import seed_everything
from scripts.compare_geometry_runs import lidar_normals


class FixedPoseSurface(SharedFieldBA):
    def __init__(self, meta, train_ids, steps, output, rays, normals, valid, intervals, eligible, normal_weight):
        super().__init__(meta, train_ids, steps, output, BASettings(),
                         GeometrySettings(mode='surface', start=0))
        self.observations = rays, normals, valid, intervals, eligible
        self.normal_weight = normal_weight

    def initialize(self, cameras):
        super().initialize(cameras)
        rays, normals, valid, self.intervals, eligible = self.observations
        self.rays = rays
        self.target_normals = torch.from_numpy(normals).cuda()
        self.valid_normals = torch.from_numpy(valid).cuda()
        self.eligible = torch.from_numpy(eligible).cuda()
        self.camera_snapshots = [camera.w2c.clone() for camera in cameras]
        self.cameras = cameras

    def update_poses(self, model, cameras, iteration):
        if iteration % 1000 == 0:
            if any(not torch.equal(camera.w2c, saved) for camera, saved in zip(cameras, self.camera_snapshots)):
                raise RuntimeError('Fixed-pose experiment changed a camera')

    def add_lidar_loss(self, model, iteration, loss):
        if self.field is None:
            self.field = LidarRayField(model, self.rays, .15, intervals=self.intervals)
        indices = torch.randint(len(self.eligible), (512,), generator=self.sampler, device='cuda')
        rays = self.eligible[indices]
        free, hit = self.field.optical_depth(rays)
        range_loss = (2 * torch.log1p(first_return_nll(free, hit) / 2)).mean()
        normal_loss = loss.new_zeros(())
        if self.normal_weight:
            normal_loss = self.field.normal_loss(rays, self.target_normals, self.valid_normals)
        if iteration % 1000 == 0:
            record = dict(step=iteration, range_loss=float(range_loss.detach()),
                          lidar_normal_loss=float(normal_loss.detach()),
                          reliable_samples=int(self.valid_normals[rays].sum()),
                          normal_samples=int((self.valid_normals[rays] & (self.field.hit_leaves[rays] >= 0)).sum()))
            with (self.output / 'lidar_updates.jsonl').open('a') as f:
                f.write(json.dumps(record) + '\n')
            print(record, flush=True)
        return loss + .002 * range_loss + self.normal_weight * normal_loss


def band_coverage(intervals, ray_count):
    rows = np.repeat(np.arange(ray_count), np.diff(intervals.offsets))
    lengths = np.zeros(ray_count)
    np.add.at(lengths, rows[intervals.in_band],
              intervals.stop[intervals.in_band] - intervals.start[intervals.in_band])
    return lengths > 1e-6


@torch.inference_mode()
def evaluate(out, roots, iterations, meta, poses, train_ids, test_ids, prepared):
    comparison = out / 'comparison'
    comparison.mkdir(exist_ok=True)
    test = DataPack(str(prepared), use_test=True, test_every=int(test_ids[1]-test_ids[0])).get_test_cameras()
    measured = load_lidar_rays(meta, 512, split='test', max_scans=32, seed=1289)
    truth_normals, truth_support = lidar_normals(meta, measured)
    selected = np.linspace(0, len(test_ids)-1, 4, dtype=int)
    rows = [dict(frame=int(index)) for index in test_ids]
    depths, normals, supports = {}, {}, {}
    previews = {key: {} for key in ('rgb', 'depth', 'normal')}
    rendering = {}
    for name, root in roots.items():
        model = load_model(root, iterations[name])
        field = SH0RayField(model, near=.02, far=40.)
        depths[name], normals[name], supports[name] = ray_surfaces(field, measured.origins, measured.directions)
        folder = comparison / name
        folder.mkdir(exist_ok=True)
        for key in previews:
            previews[key][name] = []
        scores = []
        for index, (frame, camera) in enumerate(zip(test_ids, test)):
            camera = camera_with_pose(camera, poses[frame])
            pkg = model.render(camera, output_depth=True, output_normal=True, output_T=True)
            psnr, ssim = render_scores(pkg['color'], camera.image.cuda())
            scores.append((psnr, ssim))
            rows[index][name + '_psnr_db'], rows[index][name + '_ssim'] = psnr, ssim
            write_image(folder / f'{frame:06d}.png', bgr8(pkg['color']))
            if index in selected:
                depth = pkg['depth'][2]
                valid = (depth > 0) & (pkg['T'][0] < .5)
                d8 = (depth.clamp(1, 80).log() / np.log(80) * 255).byte().cpu().numpy()
                colored = cv2.applyColorMap(d8, cv2.COLORMAP_TURBO)
                colored[~valid.cpu().numpy()] = 0
                normal = torch.nn.functional.normalize(pkg['normal'], dim=0)
                normal = torch.where(valid, normal * .5 + .5, 0.)
                previews['rgb'][name].append(bgr8(pkg['color']))
                previews['depth'][name].append(colored)
                previews['normal'][name].append(bgr8(normal))
        mean = np.mean(scores, axis=0)
        rendering[name] = dict(psnr_db=float(mean[0]), ssim=float(mean[1]))
        del field, model
        torch.cuda.empty_cache()
    names = list(roots)
    common = np.logical_and.reduce(list(supports.values()))
    common_normals = common & truth_support
    if common.sum() < 100 or common_normals.sum() < 100:
        raise ValueError('Insufficient common LiDAR support for geometry evaluation')
    geometry = {}
    for name in names:
        error = np.abs(depths[name] - measured.ranges)
        angle = np.rad2deg(np.arccos(np.abs((normals[name] * truth_normals).sum(1)).clip(0, 1)))
        geometry[name] = dict(coverage=float(supports[name].mean()),
                             median_range_error_m=float(np.median(error[common])),
                             mean_range_error_m=float(error[common].mean()),
                             within_15cm=float((error[common] <= .15).mean()),
                             median_normal_error_deg=float(np.median(angle[common_normals])))
    for key, packages in previews.items():
        mosaics = [panel(int(test_ids[index]), [bgr8(test[index].image)] + [packages[n][j] for n in names],
                         ['Ground truth'] + names) for j, index in enumerate(selected)]
        write_image(comparison / f'{key}.jpg', np.vstack(mosaics))
    write_rows(comparison / 'render_per_frame.csv', rows)
    report = dict(rendering=rendering, geometry=geometry, common_rays=int(common.sum()),
                  common_normals=int(common_normals.sum()), heldout_scans=len(measured.scan_names),
                  camera_poses='One fixed optimized pose table for all arms, including held-out queries',
                  heldout_pose_protocol='Frozen from the reference run, which localized held-out poses using their own RGB',
                  point_reprojection='EasyColor LiDAR coloring and reprojection is identical across arms at fixed camera/LiDAR poses',
                  heldout_rgb_updates_scene_in_this_experiment=False)
    (comparison / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


@torch.inference_mode()
def diagnose(out):
    """Separate normal fitting at measured training hits from the rendered surface."""
    out = out.resolve()
    meta = json.loads((out / 'input_manifest.json').read_text())
    run = json.loads((out / 'run.json').read_text())
    if run['status'] != 'complete':
        raise ValueError('Diagnostics require a completed experiment')
    rays = load_lidar_rays(meta, 128, seed=run['seed'])
    target, reliable = training_surface_observations(meta, rays)
    reference = Path(run['reference']) / 'joint_ba'
    iteration = run['source_iteration']
    state = torch.load(reference / 'checkpoints' / f'iter{iteration:06d}_model.pt',
                       mmap=True, map_location='cpu', weights_only=True)
    intervals = trace_intervals(rays, state['octpath'].numpy(), state['octlevel'].numpy(), MAX_NUM_LEVELS,
                                (state['scene_center'] - .5 * state['scene_extent']).numpy(),
                                state['scene_extent'].item(), .15)
    del state
    rows = np.repeat(np.arange(len(rays.ranges)), np.diff(intervals.offsets))
    hit = (intervals.start <= rays.ranges[rows]) & (intervals.stop >= rays.ranges[rows])
    leaves = np.full(len(rays.ranges), -1, np.int64)
    leaves[rows[hit]] = intervals.leaves[hit]
    ids = np.flatnonzero(reliable & (leaves >= 0))
    hits = rays.origins[ids] + rays.directions[ids] * rays.ranges[ids, None]
    at_hit, depth, normal, support = {}, {}, {}, {}
    for name in ('Start', 'A', 'B', 'C'):
        model = load_model(reference if name == 'Start' else out / name / 'joint_ba',
                           iteration if name == 'Start' else iteration + run['updates'])
        local = torch.from_numpy(leaves[ids]).cuda()
        density = model._geo_grid_pts.flatten()[model.vox_key[local]]
        size = model.vox_size[local]
        field = SimpleNamespace(minimum=model.vox_center[local] - .5 * size, size=size, density=density)
        n, _ = normal_at(field, torch.arange(len(local), device='cuda'), torch.from_numpy(hits).cuda())
        at_hit[name] = n.cpu().numpy()
        rendered = SH0RayField(model, near=.02, far=40.)
        depth[name], normal[name], support[name] = ray_surfaces(rendered, rays.origins[ids], rays.directions[ids])
        del rendered, model, field, density, n, local, size
        gc.collect()
        torch.cuda.empty_cache()
    common = np.logical_and.reduce(list(support.values()))
    if not len(ids) or not common.any():
        raise ValueError('No common training surface observations')

    def angle(values):
        return np.rad2deg(np.arccos(np.abs((values * target[ids]).sum(1)).clip(0, 1)))

    metrics = {}
    for name in at_hit:
        signed = depth[name] - rays.ranges[ids]
        metrics[name] = dict(measurement_point_median_normal_error_deg=float(np.median(angle(at_hit[name]))),
            rendered_surface_median_normal_error_deg=float(np.median(angle(normal[name])[common])),
            rendered_median_abs_range_error_m=float(np.median(np.abs(signed[common]))),
            rendered_surface_before_narrow_band_fraction=float((signed[common] < -.05).mean()),
            rendered_surface_after_narrow_band_fraction=float((signed[common] > .05).mean()))
    report = dict(scope='Training observations only; diagnostic, not held-out validation',
                  reliable_rays=int(reliable.sum()), measurement_supported_rays=len(ids),
                  common_render_supported_rays=int(common.sum()), metrics=metrics)
    (out / 'comparison/training_surface_diagnostic.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, default=ROOT / 'output/EasyColor/Campus_obj/20261119_232008')
    parser.add_argument('--updates', type=int, default=5000)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--diagnose', type=Path, help='Diagnose measured-hit versus rendered normals in a completed run')
    args = parser.parse_args()
    if args.diagnose is not None:
        print(json.dumps(diagnose(args.diagnose), indent=2))
        return
    if args.updates <= 0:
        parser.error('--updates must be positive')
    reference = args.reference.resolve()
    previous = json.loads((reference / 'run.json').read_text())
    if previous['status'] != 'complete' or previous['lidar_trajectory'] != 'fixed':
        raise ValueError('Expected a completed fixed-LiDAR reference')
    iteration = previous['steps_per_arm']
    checkpoint = reference / 'joint_ba/checkpoints' / f'iter{iteration:06d}_model.pt'
    out = args.output_dir or ROOT / 'output/EasyColor' / previous['sequence'] / datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')
    out.mkdir(parents=True, exist_ok=False)
    report = dict(status='running', experiment='fixed-pose LiDAR surface constraints', reference=str(reference),
                  source_iteration=iteration, updates=args.updates, pose_optimization=False,
                  topology='fixed', optimizer='Common fresh SparseAdam state, final-stage learning rates',
                  arms={}, seed=3721)
    with checkpoint.open('rb') as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    report['checkpoint_sha256'] = digest.hexdigest()
    report_path = out / 'run.json'

    def save():
        temp = report_path.with_suffix('.tmp')
        temp.write_text(json.dumps(report, indent=2) + '\n')
        temp.replace(report_path)

    save()
    print(f'Output: {out}', flush=True)
    started = perf_counter()
    try:
        torch.cuda.set_device(0)
        with TemporaryDirectory(prefix='svcolor_lidar_surface_') as temporary:
            prepared = Path(temporary) / 'input'
            original = Path(previous['prepared']) / 'easycolor.json'
            meta = json.loads(original.read_text()) if original.is_file() else capture_metadata(
                previous['source'], ROOT / 'cfg/easycolor_r3lio_calibration.yaml')
            meta = prepare_ba_input(meta, reference / 'pose_final.txt', prepared)
            poses = np.asarray([frame['w2c'] for frame in meta['frames']])
            train_ids = np.asarray(previous['train_frames'])
            test_ids = np.asarray(previous['heldout_frames'])
            write_camera_table(out / 'camera_poses.txt', meta['frames'])
            # Save a lightweight manifest to reproduce raw-input association after temporary cleanup.
            (out / 'input_manifest.json').write_text(json.dumps(meta, indent=2) + '\n')
            rays = load_lidar_rays(meta, 128, seed=3721)
            target_normals, reliable = training_surface_observations(meta, rays)
            state = torch.load(checkpoint, map_location='cpu', mmap=True, weights_only=True)
            minimum = (state['scene_center'] - .5 * state['scene_extent']).numpy()
            arguments = (rays, state['octpath'].numpy(), state['octlevel'].numpy(),
                         MAX_NUM_LEVELS, minimum, state['scene_extent'].item())
            wide = trace_intervals(*arguments, .15)
            narrow = trace_intervals(*arguments, np.where(reliable, .05, .15))
            eligible = np.flatnonzero(band_coverage(wide, len(rays.ranges)) & band_coverage(narrow, len(rays.ranges)))
            print(dict(rays=len(rays.ranges), reliable=int(reliable.sum()), eligible=len(eligible),
                       reliable_eligible=int(reliable[eligible].sum())), flush=True)
            if len(eligible) < 100 or reliable[eligible].sum() < 100:
                raise ValueError('Insufficient common rays or reliable training surface observations')
            report['observations'] = dict(rays=len(rays.ranges), reliable=int(reliable.sum()),
                                           common_eligible=len(eligible), reliable_eligible=int(reliable[eligible].sum()),
                                           plane_neighbors=[20, 50], max_neighbor_radius_m=.5,
                                           max_plane_std_m=.02, max_cross_scan_plane_error_m=.03,
                                           max_normal_disagreement_deg=10, min_incidence_cos=.3,
                                           neighboring_training_scans=6, required_confirmations=2)
            print(report['observations'], flush=True)
            config = yaml.safe_load((reference / 'joint_ba/config.yaml').read_text())
            cfg.set_new_allowed(True)
            cfg.merge_from_other_cfg(type(cfg)(config))
            cfg.data.source_path = str(prepared)
            cfg.procedure.n_iter = iteration + args.updates
            cfg.procedure.prune_until = 0
            cfg.procedure.subdivide_until = 0
            cfg.optimizer.geo_lr = .0025
            cfg.optimizer.sh0_lr = .001
            cfg.optimizer.shs_lr = .000025
            cfg.optimizer.lr_decay_ckpt = []
            save()
            del state
            roots = {'Start': reference / 'joint_ba'}
            iterations = {'Start': iteration}
            from train import training
            for name, intervals, normal_weight in (('A', wide, 0.), ('B', narrow, 0.), ('C', narrow, .001)):
                seed_everything(3721)
                folder = out / name / 'joint_ba'
                (folder / 'checkpoints').mkdir(parents=True)
                os.link(checkpoint, folder / 'checkpoints' / checkpoint.name)
                (folder / 'config.yaml').write_text(cfg.dump())
                hook = FixedPoseSurface(meta, train_ids, cfg.procedure.n_iter, folder, rays, target_normals,
                                        reliable, intervals, eligible, normal_weight)
                options = SimpleNamespace(model_path=str(folder), load_iteration=iteration, load_optimizer=False,
                    resume_next_iteration=True, test_iterations=[], pg_view_every=0, checkpoint_iterations=[],
                    save_optimizer=False, save_quantized=False, scene_hooks=hook,
                    progress_preview=partial(write_training_preview, out / name / 'mid'))
                arm_started = perf_counter()
                report['arms'][name] = dict(status='running', normal_weight=normal_weight,
                                           reliable_half_band_m=.15 if name == 'A' else .05, other_half_band_m=.15)
                save()
                training(options)
                np.testing.assert_array_equal(hook.poses, poses)
                report['arms'][name].update(status='complete', seconds=perf_counter()-arm_started)
                roots[name], iterations[name] = folder, cfg.procedure.n_iter
                del hook, options
                gc.collect()
                torch.cuda.empty_cache()
                save()
            report['metrics'] = evaluate(out, roots, iterations, meta, poses, train_ids, test_ids, prepared)
            report['status'] = 'complete'
    except BaseException as error:
        report.update(status='failed', error=str(error))
        raise
    finally:
        report['seconds'] = perf_counter() - started
        save()


if __name__ == '__main__':
    main()
