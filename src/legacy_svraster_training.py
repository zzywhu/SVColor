"""Compare fixed-pose official SVRaster and track-free shared-field BA on EasyColor."""
import argparse
from dataclasses import asdict
from datetime import datetime
from functools import partial
import gc
import json
import os
from pathlib import Path
from shutil import copyfile
from tempfile import mkdtemp
from time import perf_counter
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import numpy as np
import torch
import yaml

from src.config import cfg, CfgNode
from src.geometry_regularization import GeometrySettings
from src.dataloader.data_pack import DataPack
from src.dataloader.pose_inputs import camera_table, split_frame_indices, write_camera_table
from src.dataloader.reader_easycolor import capture_metadata
from src.shared_svraster_ba import BASettings, SharedFieldBA, prepare_ba_input, write_training_preview
from src.utils.system_utils import seed_everything

ROOT = Path(__file__).resolve().parents[1]


def run_arm(directory, hooks=None, *, preview_dir=None):
    from train import training

    seed_everything(cfg.procedure.seed)
    directory.mkdir(exist_ok=True)
    (directory / 'config.yaml').write_text(cfg.dump())
    args = SimpleNamespace(model_path=str(directory), load_iteration=None, load_optimizer=False,
                           test_iterations=[], pg_view_every=0, checkpoint_iterations=[],
                           save_optimizer=False, save_quantized=False, scene_hooks=hooks,
                           progress_preview=partial(write_training_preview, preview_dir) if preview_dir else None)
    training(args)
    gc.collect()
    torch.cuda.empty_cache()


def main(argv=None, *, formal=False):
    description = 'Train the SVColor shared field and refine camera poses with fixed LiDAR poses.' if formal else __doc__
    epilog = 'Use --backend corner for the earlier corner-SH workflow or --mode pose for pose-only refinement.'
    parser = argparse.ArgumentParser(description=description, epilog=epilog if formal else None)
    parser.add_argument('--sequence', default='Campus_obj')
    parser.add_argument('--capture-root', type=Path,
                        default=Path('/media/zzy/T7/SLAM_DATASET/EasyColor-Dataset/r3lio'))
    parser.add_argument('--calibration', type=Path, default=ROOT / 'cfg/easycolor_r3lio_calibration.yaml')
    parser.add_argument('--initial-pose', type=Path, help='Default: pose/pose_init.txt in the capture')
    parser.add_argument('--output-dir', type=Path, help='Explicit run directory')
    parser.add_argument('--steps', '--scene-steps', type=int, default=30_000 if formal else 20_000,
                        help='Number of training steps (default: %(default)s)')
    parser.add_argument('--test-every', type=int, default=8,
                        help='Hold out every Nth image' + (' (0 uses all images for training)' if formal else ''))
    parser.add_argument('--pose-start', type=int, default=BASettings.pose_start)
    parser.add_argument('--pose-every', type=int, default=BASettings.pose_every)
    parser.add_argument('--lidar-weight', type=float, default=BASettings.lidar_weight)
    parser.add_argument('--camera-sh-weight', type=float, default=.25 if formal else BASettings.camera_sh_weight)
    parser.add_argument('--geometry-regularization', choices=('off', 'surface', 'multiview'),
                        default='surface' if formal else 'off',
                        help='Surface rectification and normal consistency, with optional multi-view feedback')
    parser.add_argument('--geometry-from', type=int, default=16_000 if formal else 4000,
                        help='Start the geometry weight ramp (default: %(default)s)')
    if formal:
        parser.add_argument('--dataset', default='EasyColor', help='Dataset name in the output path')
        parser.add_argument('--output-root', type=Path, default=ROOT / 'output')
        parser.add_argument('--data-dir', type=Path, help='Raw capture or prepared EasyColor sequence')
        parser.set_defaults(optimize_lidar=False, reference_run=None, prepared=None)
    else:
        parser.add_argument('--optimize-lidar', action='store_true', help='Experiment with LiDAR keyframe refinement')
        parser.add_argument('--reference-run', type=Path, help='Completed fixed-LiDAR SVColor comparison run')
        parser.add_argument('--prepared', type=Path, help='Reuse the prepared EasyColor adapter for a matched baseline')
        parser.set_defaults(dataset='EasyColor', output_root=ROOT / 'output', data_dir=None)
    args = parser.parse_args(argv)
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    if (any(Path(name).name != name or name in ('', '.', '..') for name in (args.dataset, args.sequence)) or
            min(args.pose_start, args.pose_every) < 1 or args.test_every < (0 if formal else 2) or args.test_every == 1 or
            args.steps < args.pose_start + 500 or not np.isfinite(args.lidar_weight) or args.lidar_weight < 0 or
            not np.isfinite(args.camera_sh_weight) or args.camera_sh_weight < 0 or
            (args.optimize_lidar and not args.lidar_weight) or args.geometry_from < 0):
        parser.error('Invalid sequence name, holdout interval, loss weight, or pose update schedule')
    started = perf_counter()
    out = (args.output_dir or args.output_root / args.dataset / args.sequence /
           datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')).resolve()
    reference = args.reference_run.resolve() if args.reference_run else None
    reference_report = json.loads((reference / 'run.json').read_text()) if reference else None
    if reference_report and (reference_report['status'] != 'complete' or reference_report['steps_per_arm'] != args.steps):
        raise ValueError('The reference must be complete and use the same RGB training budget')
    prepared = args.prepared or (Path(reference_report['prepared']) if reference_report else None)
    if prepared:
        prepared = prepared.resolve()
        meta = json.loads((prepared / 'easycolor.json').read_text())
        if args.initial_pose:
            requested = camera_table(args.initial_pose, meta['frames'])
            np.testing.assert_allclose(requested, np.asarray([f['w2c'] for f in meta['frames']]), rtol=0, atol=1e-8,
                                       err_msg='The requested initial poses differ from the prepared poses')
    else:
        raw = (args.data_dir or args.capture_root / args.sequence).resolve()
        manifest = raw / 'easycolor.json'
        if args.data_dir and manifest.is_file():
            meta = json.loads(manifest.read_text())
            raw = Path(meta['source'])
        else:
            meta = capture_metadata(raw, args.calibration)
        prepared = Path(mkdtemp(prefix='svraster_ba_')) / 'input'
        meta = prepare_ba_input(meta, (args.initial_pose or raw / 'pose/pose_init.txt').resolve(), prepared)
    train, test = split_frame_indices(len(meta['frames']), args.test_every)
    initial = np.asarray([f['w2c'] for f in meta['frames']])
    torch.cuda.set_device(torch.device('cuda:0'))
    out.mkdir(parents=True, exist_ok=args.output_dir is not None)
    initial_path = out / 'pose_init.txt'
    if initial_path.exists():
        np.testing.assert_allclose(camera_table(initial_path, meta['frames']), initial, rtol=0, atol=1e-8)
    else:
        write_camera_table(initial_path, meta['frames'])
    cfg.data.source_path = str(prepared)
    cfg.data.eval = bool(len(test))
    cfg.data.test_every = args.test_every
    cfg.procedure.n_iter = args.steps
    if formal:
        cfg.procedure.subdivide_until = 24_000
        cfg.procedure.prune_until = 27_000
    geometry = GeometrySettings(mode=args.geometry_regularization, start=args.geometry_from)
    cfg.geometric = CfgNode(asdict(geometry))
    print(f'Output: {out}', flush=True)
    settings = BASettings(pose_start=args.pose_start, pose_every=args.pose_every,
                          lidar_weight=args.lidar_weight, camera_sh_weight=args.camera_sh_weight,
                          optimize_lidar=args.optimize_lidar, seed=cfg.procedure.seed)
    report = dict(status='running', dataset=args.dataset, sequence=args.sequence,
                  prepared=str(prepared), source=meta['source'],
                  initial_pose_source=meta.get('camera_pose_source'), steps_per_arm=args.steps,
                  settings=asdict(settings), train_count=len(train), heldout_count=len(test),
                  geometry=asdict(geometry),
                  lidar_trajectory='optimized keyframes' if args.optimize_lidar else 'fixed',
                  reference_run=str(reference) if reference else None,
                  camera_model='independent per-frame world-to-camera',
                  renderer='Official SVRaster RGB, pruning and subdivision')
    report_path = out / 'run.json'
    if (out / 'joint_ba' / 'pose_final.txt').is_file() and report_path.is_file():
        previous = json.loads(report_path.read_text())
        previous_settings = dict(asdict(BASettings()), **previous.get('settings', {}))
        if previous_settings != report['settings']:
            raise ValueError('The joint arm in this directory used different BA settings')

    def save_report():
        temp = out / 'run.json.tmp'
        temp.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        temp.replace(report_path)

    try:
        systems = formal or reference is not None or args.optimize_lidar or args.camera_sh_weight > 0
        for arm in (('joint_ba',) if systems else ('fixed_pose', 'joint_ba')):
            directory = out / arm
            checkpoint = directory / 'checkpoints' / f'iter{args.steps:06d}_model.pt'
            if checkpoint.is_file():
                existing = yaml.safe_load((directory / 'config.yaml').read_text())
                if existing != yaml.safe_load(cfg.dump()):
                    raise ValueError(f'Completed checkpoint config differs from the comparison config: {directory}')
                print(f'Reusing completed {arm}: {checkpoint}', flush=True)
                continue
            if directory.exists() and any(directory.iterdir()):
                raise FileExistsError(f'Incomplete training directory exists: {directory}')
            report['phase'] = arm
            save_report()
            hooks = SharedFieldBA(meta, train, args.steps, directory, settings, geometry) if arm == 'joint_ba' else None
            run_arm(directory, hooks, preview_dir=out / 'mid' if formal else None)
            del hooks
            gc.collect()
            torch.cuda.empty_cache()
        history = out / 'joint_ba' / 'pose_updates.jsonl'
        updates = [json.loads(line) for line in history.read_text().splitlines()]
        report['pose_blocks'] = len(updates)
        report['successful_pose_blocks'] = sum(any(step['accepted'] for step in event.get('history', []))
                                              for event in updates)
        final = camera_table(out / 'joint_ba' / 'pose_final.txt', meta['frames'])
        if not np.allclose(initial[test], final[test], rtol=0, atol=1e-8):
            raise RuntimeError('Joint optimization changed a held-out pose')
        final[test] = initial[test]
        report['phase'] = 'evaluation'
        save_report()
        if len(test):
            pack = DataPack(str(prepared), use_test=True, test_every=args.test_every)
        if not len(test):
            report.update(status='complete', evaluation_path=None)
        elif systems:
            from src.svraster_system_eval import evaluate_systems

            lidar_trajectory = out / 'joint_ba' / 'lidar_poses.txt' if args.optimize_lidar else None
            result = evaluate_systems(out, reference, args.steps, pack, meta, train, test, initial, final,
                                      lidar_trajectory=lidar_trajectory)
            report.update(status='complete', **result,
                          evaluation_path=str(out / 'comparison' / 'easycolor_reprojection'))
        else:
            from src.shared_svraster_eval import evaluate_pair

            result = evaluate_pair(out, args.steps, pack, meta, train, test, initial, final)
            report.update(status='complete', rendering=result['rendering'],
                          rendering_on_joint_queries=result['rendering_on_joint_queries'],
                          pose_reprojection=result['pose_reprojection'],
                          localization=result['localization'],
                          evaluation_path=str(out / 'comparison' / 'optimized_poses'))
        if formal:
            final_path = (Path(report['evaluation_path']) / 'camera_poses.txt' if len(test)
                          else out / 'joint_ba' / 'pose_final.txt')
            copyfile(final_path, out / 'pose_final.txt')
        print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    except BaseException as error:
        report.update(status='failed', error=str(error))
        raise
    finally:
        report['seconds_in_this_invocation'] = perf_counter() - started
        save_report()


if __name__ == '__main__':
    main()
