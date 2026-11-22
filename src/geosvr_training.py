"""SVColor on the complete native GeoSVR reconstruction pipeline."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import yaml
import signal
from time import perf_counter
from zoneinfo import ZoneInfo

from src.geosvr_backend import prepare
from src.geosvr_input import export
from src.geosvr_cache import attach_mono_cache

ROOT = Path(__file__).resolve().parents[1]
GEOPYTHON = Path.home()/'anaconda3/envs/geosvr/bin/python'


def save(path, report):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(report, indent=2)+'\n')
    temp.replace(path)


def component(value):
    if not value or Path(value).name != value or value in {'.', '..'}:
        raise argparse.ArgumentTypeError('Expected a single directory name')
    return value


def parse_options(argv=None, *, formal=False):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--config', type=Path, help='SVColor YAML defaults; command-line options override it')
    parser.add_argument('--dataset', type=component, default='EasyColor')
    parser.add_argument('--sequence', type=component, default='Campus_obj')
    parser.add_argument('--capture-root', type=Path, default=Path('/media/zzy/T7/SLAM_DATASET/EasyColor-Dataset/r3lio'))
    parser.add_argument('--calibration', type=Path, default=ROOT/'cfg/easycolor_r3lio_calibration.yaml')
    parser.add_argument('--initial-pose', type=Path)
    parser.add_argument('--scene-steps', '--steps', type=int, default=30000)
    parser.add_argument('--schedule-steps',type=int,help='Keep a full native schedule while running a shorter diagnostic')
    parser.add_argument('--fixed-pose', action='store_true')
    parser.add_argument('--color-layout',choices=('voxel','corner','corner_sh0'),default='voxel')
    parser.add_argument('--camera-pixels',choices=('legacy','opencv'),help='Native ray-center adapter; legacy preserves existing controls')
    parser.add_argument('--schedule',choices=('legacy','coupled'),default='legacy')
    parser.add_argument('--map-recovery',choices=('coverage','steps','none'),default='coverage')
    parser.add_argument('--prune-confirmations',type=int,choices=(1,2),default=2)
    parser.add_argument('--sh-warmup',type=int,default=0,help='Keep SH0 only until this step; zero preserves native SH')
    parser.add_argument('--sh-ramp',type=int,default=1000,help='Updates between subsequent higher SH degree releases')
    parser.add_argument('--lidar-weight', type=float, default=.002)
    parser.add_argument('--pose-start', type=int)
    parser.add_argument('--pose-every', type=int)
    parser.add_argument('--pose-stop-margin', type=int)
    parser.add_argument('--pose-parameterization',choices=('camera','extrinsic-body','extrinsic-time'),default='camera',
                        help='Camera SE3, shared extrinsic plus free pose copies, or shared extrinsic plus per-image time offsets; physical LiDAR stays fixed')
    parser.add_argument('--time-shift-bound',type=float,default=1.,help='Seconds around initial nearest LiDAR association (time model only)')
    parser.add_argument('--time-step-bound',type=float,default=.1,help='Maximum seconds per LM update (time model only)')
    parser.add_argument('--pose-safeguard',choices=('off','relative','validation','both'),default='off',
                        help='Experimental correction-motion prior and separate per-camera validation patches')
    parser.add_argument('--pose-backend',choices=('pairwise','shared-surface'),default='pairwise')
    parser.add_argument('--pose-photo',choices=('gray','ncc'),default='gray',help='Five-point gray difference or native-surface7x7planar NCC for camera BA')
    parser.add_argument('--camera-confidence',choices=('off','adaptive','hard'),default='off',help='Off,soft map weights,or gross-error BA with a strict map-camera whitelist')
    parser.add_argument('--pose-update-policy',choices=('baseline','lookahead-rgb'),default='baseline',
                        help='Baseline BA or planned-camera BA with native full-image RGB rollback; never changes map admission')
    parser.add_argument('--ba-sampling',choices=('baseline','rendered-depth','lidar-supported'),default='baseline',
                        help='Original textured patches, same sampler inside valid rendered depth <=30m, or LiDAR-supported rays')
    parser.add_argument('--ba-sh-weight',type=float,default=.25,
                        help='Frozen-field SH RGB camera factor weight;0 disables it only during BA, not map color training')
    parser.add_argument('--surface-patches',type=int,default=768,help='Maximum shared surface patches per BA block; all cameras remain eligible')
    parser.add_argument('--relative-position-sigma',type=float,default=.05,help='Correction difference sigma in metres per median frame interval')
    parser.add_argument('--relative-rotation-deg',type=float,default=1.,help='Correction difference sigma in degrees per median frame interval')
    parser.add_argument('--reference-run', type=Path)
    parser.add_argument('--load-iteration', type=int, default=15000)
    parser.add_argument('--restore-state',action='store_true',help='Continue reference checkpoint with optimizer, cameras, controller and RNG to its original final iteration')
    parser.add_argument('--checkpoint-every',type=int,default=5000)
    parser.add_argument('--extra-checkpoints',nargs='+',type=int,default=[])
    parser.add_argument('--map-lr-decay',type=float,help='Override map learning-rate decay multiplier;1 disables the decay')
    parser.add_argument('--heldout-rounds', type=int, default=4, help='Frozen-field query localization rounds; each contains four LM steps')
    parser.add_argument('--geosvr-python', type=Path, default=GEOPYTHON)
    parser.add_argument('--cache-root', type=Path, default=ROOT/'.cache')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--skip-evaluation', action='store_true')
    parser.add_argument('--prepare-only', action='store_true', help='Export input, configuration and command without starting training')
    parser.add_argument('--dry-run', action='store_true', help='Print resolved options without creating files or starting workers')
    parser.add_argument('--evaluate-only', type=Path, metavar='RUN', help='Evaluate an existing trained run with its saved final poses')
    selector = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    selector.add_argument('--config', type=Path)
    selected, _ = selector.parse_known_args(argv)
    base_config = ROOT/'cfg/svcolor.yaml' if formal else None
    config = selected.config or base_config
    if config is not None:
        try:
            values = {}
            files = [base_config] if base_config is not None else []
            if selected.config is not None and selected.config not in files:
                files.append(selected.config)
            for path in files:
                loaded = yaml.safe_load(path.read_text())
                if not isinstance(loaded, dict):
                    raise ValueError('Expected a mapping of option names to default values')
                values.update(loaded)
            actions = {action.dest: action for action in parser._actions}
            for key, value in values.items():
                if key not in actions or key in ('help', 'config', 'evaluate_only', 'dry_run', 'prepare_only'):
                    raise ValueError(f'Unknown or unsupported config option: {key}')
                action = actions[key]
                if isinstance(action, argparse._StoreTrueAction):
                    if type(value) is not bool:
                        raise ValueError(f'{key} must be boolean')
                elif value is not None and action.type is not None:
                    items = value if action.nargs == '+' else [value]
                    if action.type is int and any(type(item) is not int for item in items):
                        raise ValueError(f'{key} must be an integer')
                    value = ([action.type(item) for item in value]
                             if action.nargs == '+' else action.type(value))
                if value is not None and action.choices is not None and value not in action.choices:
                    raise ValueError(f'Unsupported {key}: {value}')
                values[key] = value
            parser.set_defaults(**values, config=config.resolve())
        except (OSError, ValueError, TypeError, yaml.YAMLError) as error:
            parser.error(f'Invalid config {config}: {error}')
    args = parser.parse_args(argv)
    return parser, args


def worker_environment(record):
    env = os.environ.copy()
    env.update(PYTHONPATH=os.pathsep.join((record['cuda_path'], record['checkout'], str(ROOT))),
        SVCOLOR_GEOSVR_SETTINGS=str(Path(record['prepared']).parent/'hooks.json'),
        HF_HOME=str(ROOT/'third_party/GeoSVR/.cache/huggingface'),
        HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
        CUDA_VISIBLE_DEVICES=env.get('CUDA_VISIBLE_DEVICES', '0'),
        OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', NUMBA_NUM_THREADS='8',
        CUDA_HOME='/usr/local/cuda-11.8', PATH='/usr/local/cuda-11.8/bin:'+env.get('PATH',''),
        MPLCONFIGDIR=str(ROOT/'.cache/matplotlib'),
        PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    return env


def evaluate_run(out, record):
    """Use the same native source and CUDA extension that produced the field."""
    with (out/'evaluation.log').open('w') as log:
        subprocess.run([record['command'][0], str(ROOT/'scripts/evaluate_geosvr_ba.py'), str(out)],
            cwd=record['checkout'], env=worker_environment(record),
            stdout=log, stderr=subprocess.STDOUT, check=True)
    return json.loads((out/'evaluation.json').read_text())


def interrupt_training(signum, frame):
    raise KeyboardInterrupt('Training interrupted by signal')


def main(argv=None, *, formal=False):
    parser, args = parse_options(argv, formal=formal)
    if args.evaluate_only:
        out = args.evaluate_only.resolve()
        record = json.loads((out/'run.json').read_text())
        if record.get('backend') != 'geosvr' or record['status'] not in ('trained', 'complete', 'evaluation_failed'):
            parser.error('Evaluation requires a trained GeoSVR run')
        if args.dry_run:
            print(json.dumps(dict(run=str(out), action='evaluate', command=record['command'][0]), indent=2))
            return
        record['evaluation'] = evaluate_run(out, record)
        record['status'] = 'complete'
        record.pop('error', None)
        save(out/'run.json', record)
        return
    restored_record=None
    restore_overrides={}
    if args.restore_state:
        if not args.reference_run or args.schedule_steps is not None:
            parser.error('--restore-state requires --reference-run and preserves its existing schedule budget')
        args.reference_run=args.reference_run.resolve()
        restored_record=json.loads((args.reference_run/'run.json').read_text())
        previous=restored_record['settings']
        if args.map_lr_decay is None:args.map_lr_decay=previous.get('map_lr_decay')
        elif args.map_lr_decay!=previous.get('map_lr_decay'):restore_overrides['map_lr_decay']=args.map_lr_decay
        for key in ('schedule','map_recovery','prune_confirmations','sh_warmup','sh_ramp',
                    'lidar_weight','pose_start','pose_every','pose_stop_margin'):
            if key in previous:setattr(args,key,previous[key])
        args.heldout_rounds=previous.get('heldout_rounds',4)
        args.pose_parameterization=previous.get('pose_parameterization','camera')
        args.time_shift_bound=previous.get('time_shift_bound',1.)
        args.time_step_bound=previous.get('time_step_bound',.1)
        args.pose_safeguard=previous.get('pose_safeguard','off')
        args.pose_backend=previous.get('pose_backend','pairwise')
        args.pose_photo=previous.get('pose_photo','gray')
        args.camera_confidence=previous.get('camera_confidence','off')
        args.pose_update_policy=previous.get('pose_update_policy','baseline')
        args.ba_sampling=previous.get('ba_sampling','baseline')
        args.ba_sh_weight=previous.get('sh_weight',.25)
        args.surface_patches=previous.get('surface_patches',768)
        args.relative_position_sigma=previous.get('relative_position_sigma',.05)
        args.relative_rotation_deg=previous.get('relative_rotation_sigma',.017453292519943295)*180/3.141592653589793
        args.fixed_pose=not previous['pose_enabled']
        args.color_layout=restored_record['color_layout']
        args.initial_pose=Path(restored_record['initial_pose_source'])
        capture=Path(restored_record['source']);args.capture_root=capture.parent;args.sequence=capture.name
        previous_meta=json.loads((args.reference_run/'input_manifest.json').read_text())
        args.calibration=Path(previous_meta['calibration_source'])
        args.scene_steps=restored_record['final_iteration']-args.load_iteration
        for suffix in ('model','optim','svcolor'):
            path=args.reference_run/'geosvr/checkpoints'/f'iter{args.load_iteration:06d}_{suffix}.pt'
            if not path.is_file():parser.error(f'Missing complete recovery checkpoint: {path}')
    for name,legacy,coupled in [('pose_start',4000,1000),('pose_every',1500,500),('pose_stop_margin',500,3000)]:
        if getattr(args,name) is None:
            setattr(args,name,coupled if args.schedule=='coupled' else legacy)
    if args.schedule=='coupled' and args.reference_run and not args.restore_state:
        parser.error('Coupled scheduling currently requires a fresh run')
    if args.schedule!='coupled' and (args.map_recovery!='coverage' or args.prune_confirmations!=2):
        parser.error('Map recovery and pruning confirmation ablations require --schedule coupled')
    if args.sh_warmup<0 or args.sh_ramp<=0 or (args.sh_warmup and args.reference_run and not args.restore_state):
        parser.error('SH warmup requires nonnegative start, positive ramp and a fresh run')
    if args.reference_run:
        args.reference_run = args.reference_run.resolve()
        previous_pixels=json.loads((args.reference_run/'run.json').read_text()).get('camera_pixels','legacy')
        explicit_pixels = any(option.split('=')[0]=='--camera-pixels' for option in (sys.argv[1:] if argv is None else argv))
        if explicit_pixels and args.camera_pixels!=previous_pixels:
            parser.error('A continuation must preserve its camera pixel convention; compare a fresh run instead')
        args.camera_pixels=previous_pixels
    args.camera_pixels=args.camera_pixels or 'legacy'
    if (args.scene_steps <= 0 or args.lidar_weight < 0 or args.pose_stop_margin < 0
            or min(args.pose_start, args.pose_every,args.checkpoint_every,args.heldout_rounds) <= 0):
        parser.error('Invalid training budget or factor settings')
    if args.map_lr_decay is not None and not 0<args.map_lr_decay<=1:
        parser.error('--map-lr-decay must be in(0,1]')
    if not (0 < args.time_shift_bound < float('inf') and 0 < args.time_step_bound < float('inf')):
        parser.error('Time shift and step bounds must be positive finite seconds')
    if args.pose_safeguard!='off' and args.pose_parameterization=='extrinsic-time':
        parser.error('Pose safeguards require free per-camera SE3 variables, not the time-only model')
    if args.pose_backend=='shared-surface' and (args.pose_parameterization=='extrinsic-time' or
        args.pose_safeguard!='off' or args.schedule!='legacy' or args.lidar_weight<=0):
        parser.error('Shared-surface BA requires free SE3, native scheduling, positive LiDAR supervision and safeguard off')
    if args.surface_patches<32:parser.error('Shared surface patch budget must be at least32')
    if args.pose_photo=='ncc' and (args.pose_backend!='pairwise' or args.pose_safeguard!='off' or args.schedule!='legacy'):
        parser.error('Planar NCC currently requires pairwise BA, native scheduling and safeguard off')
    if args.camera_confidence!='off' and (args.pose_photo!='gray' or args.color_layout!='voxel' or
        args.pose_backend!='pairwise' or args.pose_safeguard!='off' or args.schedule!='legacy' or args.fixed_pose):
        parser.error('Camera confidence requires trainable gray/pairwise camera BA,voxel SH,native scheduling and safeguard off')
    if args.camera_confidence=='hard' and args.pose_parameterization=='extrinsic-time':
        parser.error('Hard filtering requires free SE3 cameras')
    if args.pose_update_policy=='lookahead-rgb' and (args.pose_parameterization!='extrinsic-body' or
        args.camera_confidence!='off' or args.pose_photo!='gray' or args.pose_backend!='pairwise' or
        args.pose_safeguard!='off' or args.schedule!='legacy' or args.fixed_pose or args.color_layout!='voxel'):
        parser.error('Look-ahead RGB control requires the shared-E free-pose gray baseline, voxel SH, native schedule and no other camera filtering')
    if args.ba_sampling=='lidar-supported' and (args.pose_update_policy!='lookahead-rgb' or args.lidar_weight<=0):
        parser.error('LiDAR-supported BA sampling requires the unfiltered look-ahead RGB profile and positive LiDAR supervision')
    if args.ba_sampling=='rendered-depth' and args.pose_backend!='pairwise':
        parser.error('Rendered-depth candidate sampling requires pairwise BA')
    if not 0 <= args.ba_sh_weight < float('inf'):
        parser.error('BA SH weight must be finite and nonnegative')
    if not (0 < args.relative_position_sigma < float('inf') and 0 < args.relative_rotation_deg < float('inf')):
        parser.error('Relative correction sigmas must be positive finite values')
    if args.schedule_steps is not None and (args.reference_run or args.schedule_steps < args.scene_steps):
        parser.error('--schedule-steps requires a fresh diagnostic and must cover its update budget')
    if args.dry_run:
        print(json.dumps(vars(args), default=str, indent=2))
        return
    if not args.geosvr_python.is_file():
        parser.error(f'GeoSVR Python not found: {args.geosvr_python}')
    if args.color_layout in ('corner','corner_sh0'):
        if args.color_layout == 'corner_sh0':
            from scripts.patch_geosvr_mixed import prepare as prepare_corner
            checkout = ROOT/'third_party/GeoSVR_Mixed'
        else:
            from scripts.patch_geosvr_corner import prepare as prepare_corner
            checkout = ROOT/'third_party/GeoSVR_Corner'
        provenance = prepare_corner()
        cuda_path = checkout/'cuda'
        if not list((cuda_path/'svraster_cuda').glob('_C*.so')):
            parser.error(f'Build the isolated {checkout.name} CUDA extension before training')
    else:
        provenance = prepare()
        checkout = ROOT/'third_party/GeoSVR_BA'
        cuda_path = ROOT/'third_party/GeoSVR/cuda'
    if not list((cuda_path/'svraster_cuda').glob('_C*.so')):
        parser.error(f'Build the GeoSVR CUDA extension before training: {cuda_path}')
    out = (args.output_dir or ROOT/'output'/args.dataset/args.sequence/datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')).resolve()
    out.mkdir(parents=True, exist_ok=False)
    source = args.capture_root/args.sequence
    pose_file = (args.initial_pose or source/'pose/pose_init.txt').resolve()
    record = export(source, args.calibration, pose_file, out/'input', camera_pixels=args.camera_pixels)
    if restored_record is not None:
        if record['pose_sha256']!=restored_record['pose_sha256']:raise ValueError('Resume input poses changed')
    meta = json.loads((out/'input/easycolor_manifest.json').read_text())
    if restored_record is not None:
        for key in ('trajectory_sha256','calibration_sha256','image_size','intrinsics','preparation'):
            if meta[key]!=previous_meta[key]:raise ValueError(f'Resume capture changed: {key}')
    (out/'input_manifest.json').write_text(json.dumps(meta, indent=2)+'\n')
    (out/'pose_init.txt').write_bytes(pose_file.read_bytes())
    # Key RGB priors by image contents, never by pose or an old output directory.
    record['mono_cache'] = attach_mono_cache(meta, args.cache_root, out/'input')
    train = [i for i in range(len(meta['frames'])) if i%8]
    test = [i for i in range(len(meta['frames'])) if not i%8]
    start = args.load_iteration if args.reference_run else 0
    end = start+args.scene_steps
    settings = dict(schedule=args.schedule,map_recovery=args.map_recovery,prune_confirmations=args.prune_confirmations,
                    sh_warmup=args.sh_warmup,sh_ramp=args.sh_ramp,map_lr_decay=args.map_lr_decay,
                    lidar_weight=args.lidar_weight, pose_enabled=not args.fixed_pose,
                    pose_start=args.pose_start, pose_every=args.pose_every, pose_stop_margin=args.pose_stop_margin,
                    heldout_rounds=args.heldout_rounds,pose_parameterization=args.pose_parameterization,
                    time_shift_bound=args.time_shift_bound,time_step_bound=args.time_step_bound)
    settings.update(pose_safeguard=args.pose_safeguard,relative_position_sigma=args.relative_position_sigma,
        relative_rotation_sigma=args.relative_rotation_deg*3.141592653589793/180,
        validation_fraction=.2,validation_relative_tolerance=.05,validation_absolute_tolerance=.02,
        validation_min_patches=6,photo_reference_samples=128)
    settings.update(pose_backend=args.pose_backend,surface_patches=args.surface_patches,
        surface_proposals=2048,surface_max_views=12,surface_min_views=3,surface_band=.15,
        surface_range_sigma=.05,surface_density_fraction=.2,surface_nll_weight=1.)
    settings.update(pose_photo=args.pose_photo,ncc_radius=3,ncc_sigma=.2)
    settings['camera_confidence']=args.camera_confidence
    settings['pose_update_policy']=args.pose_update_policy
    settings['ba_sampling']=args.ba_sampling
    settings['sh_weight']=args.ba_sh_weight
    native_budget=restored_record['schedule_steps'] if restored_record is not None else args.schedule_steps or end
    hook = dict(metadata=meta, output=str(out), steps=end, settings=settings,schedule_budget=native_budget)
    if args.restore_state:
        hook.update(resume_state=str(out/'geosvr/checkpoints'/f'iter{start:06d}_svcolor.pt'),
                    resume_prefix_start=restored_record['start_iteration'],restore_overrides=restore_overrides)
    (out/'hooks.json').write_text(json.dumps(hook, indent=2)+'\n')
    model = out/'geosvr'
    model.mkdir()
    config = checkout/'cfg/mipnerf360_mesh.yaml'
    if args.reference_run:
        reference = args.reference_run/'geosvr'
        config = reference/'config.yaml'
        (model/'checkpoints').mkdir()
        checkpoint = f'iter{start:06d}_model.pt'
        os.link(reference/'checkpoints'/checkpoint, model/'checkpoints'/checkpoint)
        if args.restore_state:
            for suffix in ('optim','svcolor'):
                checkpoint=f'iter{start:06d}_{suffix}.pt'
                os.link(reference/'checkpoints'/checkpoint,model/'checkpoints'/checkpoint)
            saved_config=yaml.safe_load(config.read_text())
            if saved_config['optimizer']['lr_decay_ckpt']==[]:
                saved_config['optimizer']['lr_decay_ckpt']=[-1]
            config=out/'resume_config.yaml'
            config.write_text(yaml.safe_dump(saved_config,sort_keys=False))
    command = [str(args.geosvr_python.resolve()), '-u', 'train.py', '--cfg_files', str(config),
        '--source_path', str(out/'input'), '--model_path', str(model), '--res_downscale', '1.0',
        '--bound_mode', 'camera_median', '--pg_view_every', '1000']
    checkpoints=list(range(((start//args.checkpoint_every)+1)*args.checkpoint_every,end,args.checkpoint_every))
    checkpoints=sorted(set(checkpoints+[step for step in args.extra_checkpoints if start<step<end]))
    if checkpoints:
        command+=['--checkpoint_iterations',*[str(step) for step in checkpoints]]
    command+=['--save_optimizer']
    if start:
        command += ['--load_iteration', str(start), '--n_iter', str(end)]
        if args.restore_state:command+=['--load_optimizer']
    else:
        command += ['--sche_mult', str((args.schedule_steps or args.scene_steps)/20000.)]
        if args.schedule_steps:
            command += ['--n_iter',str(end)]
    record.update(status='starting', backend='geosvr', algorithm='SVColor with complete GeoSVR backbone',
        entry_profile='svcolor' if formal else 'experimental', profile_config=str(args.config) if args.config else None,
        localization_protocol=dict(rounds=args.heldout_rounds, lm_steps_per_round=4, sampling='resample', field_frozen=True),
        camera_poses=('Shared extrinsic + camera-only auxiliary LiDAR poses' if args.pose_parameterization=='extrinsic-body'
                      else 'Shared extrinsic + independent image time offsets on fixed LiDAR trajectory'
                      if args.pose_parameterization=='extrinsic-time' else 'Per-frame camera BA') if not args.fixed_pose else 'Fixed input poses',
        lidar_training=args.lidar_weight > 0,
        initial_pose_source=str(pose_file), train_frames=train, heldout_frames=test,
        settings=settings, start_iteration=start, final_iteration=end, training_updates=args.scene_steps,
        pose_optimization=not args.fixed_pose, lidar_trajectory='fixed', provenance=provenance,
        color_layout=args.color_layout, cuda_path=str(cuda_path), checkout=str(checkout),
        schedule_steps=native_budget,
        recovery_checkpoints=[*checkpoints,end],
        restored_training_state=args.restore_state,effective_total_iterations=end,
        restore_overrides=restore_overrides,
        prefix_run=str(args.reference_run) if args.reference_run else None,
        optimizer='Restored official SparseAdam, camera/controller/sampler/RNG state' if args.restore_state else ('Fresh official SparseAdam; common state for matched continuation arms' if start else 'Official GeoSVR initialization'),
        supervisor_pid=os.getpid(), command=command, source=str(source), prepared=str(out/'input'))
    path = out/'run.json'
    save(path, record)
    (out/'resolved_options.json').write_text(json.dumps(vars(args), default=str, indent=2)+'\n')
    if args.config:
        (out/'svcolor.yaml').write_text(args.config.read_text())
    if args.prepare_only:
        record['status'] = 'prepared'
        save(path, record)
        print('Prepared without training:', out, flush=True)
        return
    env = worker_environment(record)
    started = perf_counter()
    print('Output:',out,flush=True)
    process = None
    old_term = signal.signal(signal.SIGTERM, interrupt_training)
    try:
        with (out/'train.log').open('w') as log:
            process = subprocess.Popen(command, cwd=checkout, env=env, stdout=log, stderr=subprocess.STDOUT)
            record.update(status='running', training_pid=process.pid)
            save(path, record)
            result = process.wait()
        if result:
            raise RuntimeError(f'Official GeoSVR training exited with code {result}; see {out}/train.log')
        record['status'] = 'trained'
        save(path, record)
        if not args.skip_evaluation:
            record['evaluation'] = evaluate_run(out, record)
        record.update(status='complete')
    except BaseException as error:
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        record.update(status='stopped' if isinstance(error, KeyboardInterrupt) else
            ('evaluation_failed' if record['status']=='trained' else 'failed'), error=str(error))
        raise
    finally:
        record['seconds'] = perf_counter()-started
        save(path, record)
        signal.signal(signal.SIGTERM, old_term)


if __name__ == '__main__':
    main()
