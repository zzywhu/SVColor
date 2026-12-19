"""Launch native GeoSVR density-only training, independently of visual BA."""
import argparse
import hashlib
from datetime import datetime
import json
from pathlib import Path
import signal
import sys
import yaml
from zoneinfo import ZoneInfo

from src.dataloader.reader_easycolor import capture_metadata
from src.training_log import logged_worker
from src.easycolor_calibration import DATA_ROOT
from src.geosvr_backend import ROOT, UPSTREAM, prepare, GEOPYTHON, worker_environment, save


def geometry_environment(record):
    env = worker_environment()
    env.update(OPENBLAS_NUM_THREADS='2', NUMBA_NUM_THREADS='8', MPLCONFIGDIR=str(ROOT/'.cache/matplotlib'),
               PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    return env


def options(argv=None,*,formal=False):
    argv=list(sys.argv[1:] if argv is None else argv)
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--profile',choices=('stable','experimental'),default='stable' if formal else 'experimental')
    p.add_argument('--config',type=Path,help='YAML overrides; stable profile automatically loads cfg/lidar_geometry.yaml')
    p.add_argument('--stabilize-at',type=int,help='Completed step at which geometry layout freezes and stable constraints start')
    p.add_argument('--sequence',default='Campus_obj')
    p.add_argument('--capture-root',type=Path,default=DATA_ROOT/'r3lio')
    p.add_argument('--calibration',type=Path)
    p.add_argument('--preview-pose',type=Path,help='Display cameras only; never enters geometry supervision')
    p.add_argument('--steps',type=int,default=4000)
    p.add_argument('--refine-at',type=int,default=2000)
    p.add_argument('--refine-steps',nargs='+',type=int,help='Completed-step boundaries for progressive native subdivision; overrides refine-at')
    p.add_argument('--initial-level',type=int,default=8)
    p.add_argument('--max-voxels',type=int,default=3000000)
    p.add_argument('--batch',type=int,default=8192)
    p.add_argument('--normal-weight',type=float,default=.01)
    p.add_argument('--normal-tolerance-deg',type=float,default=90.,help='Angle in degrees, not a cosine threshold')
    p.add_argument('--normal-reduction',choices=('image','valid'),default='valid')
    p.add_argument('--lidar-normal-weight',type=float,default=3.,help='Rendered-surface normal supervision from independently confirmed training-scan planes')
    p.add_argument('--normal-source',choices=('scan-plane','aggregate-surface'),default='scan-plane')
    p.add_argument('--surface-radius',type=float,default=.20,help='Metres of training-only aggregated quadratic surface support')
    p.add_argument('--surface-spacing',type=float,default=.04,help='Metres between local surface anchors')
    p.add_argument('--rectify-weight',type=float,default=0.)
    p.add_argument('--regularize-every',type=int,default=4)
    p.add_argument('--warmup',type=int,default=500)
    p.add_argument('--preview-every',type=int,default=1000)
    p.add_argument('--checkpoint-keep',type=int,default=0,help='Retain this many latest complete checkpoint pairs;0 keeps all for experiments')
    p.add_argument('--preview-steps',nargs='+',type=int,default=[],help='Extra intermediate checkpoints and previews')
    p.add_argument('--probe-size',type=int,default=256)
    p.add_argument('--max-train-scans',type=int,help='Diagnostic only; default keeps all training scans')
    p.add_argument('--evaluation-rays',type=int,default=512)
    p.add_argument('--prune-every',type=int,default=500,help='Training-return support pruning interval;0 disables')
    p.add_argument('--support-margin',type=float,default=0.,help='Metres of L-infinity support around training returns;0 keeps measured-hit cells only')
    p.add_argument('--support-mode',choices=('hit','surface'),default='hit')
    p.add_argument('--face-normal-weight',type=float,default=0.)
    p.add_argument('--face-density-weight',type=float,default=0.)
    p.add_argument('--face-batch',type=int,default=4096)
    p.add_argument('--face-mode',choices=('point','patch'),default='point')
    p.add_argument('--bind-hanging-nodes',action=argparse.BooleanOptionalAction,default=False,help='Exact coarse/fine face density interpolation with gradient chain rule')
    p.add_argument('--patch-position-weight',type=float,default=0.)
    p.add_argument('--patch-normal-weight',type=float,default=0.,help='Additional aggregated normal targets only where old plane labels are missing')
    p.add_argument('--surface-field-weight',type=float,default=0.,help='Tangential density-gradient penalty in trustworthy quadratic surface tubes')
    p.add_argument('--surface-field-batch',type=int,default=8192)
    p.add_argument('--surface-field-radius',type=float,default=.06)
    p.add_argument('--density-lr-final-scale',type=float,default=1.,help='Exponential decay over a fixed-topology run;1 disables')
    p.add_argument('--echo-confidence',action='store_true',help='Weight training returns using independent training-scan hit/pass-through evidence')
    p.add_argument('--echo-prune',action='store_true',help='One-time explicit-conflict pruning before freezing the training layout; preserves Adam moments')
    p.add_argument('--resume-run',type=Path)
    p.add_argument('--resume-step',type=int)
    p.add_argument('--freeze-topology',action=argparse.BooleanOptionalAction,default=False,help='Freeze the training layout; optional echo-prune runs once at initialization')
    p.add_argument('--half-band',type=float,default=.15)
    p.add_argument('--final-half-band',type=float,default=.03,help='Anneal the measured return band after warmup')
    p.add_argument('--band-anneal-end',type=int,help='Step at which the return band reaches its final width; default is half the training budget')
    p.add_argument('--probe-scales',nargs='+',type=float,default=[1.],help='Sampling scales of the LiDAR-only geometry probes, used after new-reg-from;not ray/voxel dropout')
    p.add_argument('--distortion-weight',type=float,default=0.,help='Metric first-return distribution concentration weight')
    p.add_argument('--tv-weight',type=float,default=0.,help='Summed density grid-edge TV weight; upstream coefficient convention')
    p.add_argument('--new-reg-from',type=int,default=2000)
    p.add_argument('--fine-lr-scale',type=float,default=1.,help='Density learning-rate multiplier after subdivision')
    p.add_argument('--later-lr-scale',type=float,default=.5,help='Learning-rate multiplier on subsequent progressive subdivisions')
    p.add_argument('--output-dir',type=Path)
    p.add_argument('--geosvr-python',type=Path,default=GEOPYTHON)
    p.add_argument('--dry-run',action='store_true')
    selector=argparse.ArgumentParser(add_help=False,allow_abbrev=False)
    selector.add_argument('--profile',choices=('stable','experimental'),default='stable' if formal else 'experimental')
    selector.add_argument('--config',type=Path);selected,_=selector.parse_known_args(argv)
    files=[ROOT/'cfg/lidar_geometry.yaml'] if selected.profile=='stable' else []
    if selected.config is not None and selected.config.resolve() not in [x.resolve() for x in files]:files.append(selected.config.resolve())
    actions={action.dest:action for action in p._actions};values={}
    for path in files:
        try:
            loaded=yaml.safe_load(path.read_text()) or {}
            if not isinstance(loaded,dict):raise ValueError('Expected YAML mapping')
            for key,value in loaded.items():
                if key not in actions or key in {'config','dry_run','help'}:raise ValueError('Unknown geometry option: '+key)
                action=actions[key]
                if isinstance(action,(argparse._StoreTrueAction,argparse.BooleanOptionalAction)):
                    if not isinstance(value,bool):raise ValueError('Expected boolean for '+key)
                elif value is not None and action.type is not None:
                    def convert(v):
                        if action.type is int and (isinstance(v,bool) or not isinstance(v,(int,str))):raise ValueError('Expected integer for '+key)
                        return action.type(v)
                    value=[convert(v) for v in value] if action.nargs in ('+','*') else convert(value)
                if action.choices is not None and value not in action.choices:raise ValueError('Invalid choice for '+key)
                values[key]=value
        except (OSError,ValueError,TypeError,yaml.YAMLError) as error:p.error(str(path)+': '+str(error))
    values['profile']=selected.profile
    p.set_defaults(**values);a=p.parse_args(argv)
    from src.easycolor_calibration import calibration_path
    a.calibration=calibration_path(a.capture_root/a.sequence,a.calibration)
    a.config_files=[str(path.resolve()) for path in files]
    if (min(a.steps,a.batch,a.max_voxels,a.regularize_every,a.preview_every,a.probe_size,a.evaluation_rays)<=0 or
        not 1<=a.initial_level<=14 or a.refine_at<0 or a.warmup<0 or a.checkpoint_keep<0 or
        not 0<=a.normal_weight<float('inf') or not 0<=a.rectify_weight<float('inf') or not 0<=a.lidar_normal_weight<float('inf') or
        not 0<a.normal_tolerance_deg<=180 or a.prune_every<0 or not 0<=a.support_margin<float('inf') or
        not 0<a.half_band<float('inf') or (a.final_half_band is not None and not 0<a.final_half_band<=a.half_band) or
        (a.band_anneal_end is not None and a.band_anneal_end<=a.warmup) or
        a.new_reg_from<0 or not 0<=a.distortion_weight<float('inf') or not 0<=a.tv_weight<float('inf') or
        not 0<a.fine_lr_scale<=1 or any(not .25<=s<=1 for s in a.probe_scales) or
        not 0<a.surface_radius<float('inf') or not 0<a.surface_spacing<=a.surface_radius or
        any(not 0<=s<=a.steps for s in a.preview_steps) or
        a.face_batch<=0 or not 0<a.later_lr_scale<=1 or
        not 0<=a.face_normal_weight<float('inf') or not 0<=a.face_density_weight<float('inf') or
        not 0<=a.patch_position_weight<float('inf') or not 0<=a.patch_normal_weight<float('inf') or
        not 0<=a.surface_field_weight<float('inf') or a.surface_field_batch<=0 or
        not 0<a.surface_field_radius<float('inf') or not 0<a.density_lr_final_scale<=1 or
        (a.surface_field_weight and a.surface_field_radius>.4*a.surface_radius) or
        (a.density_lr_final_scale<1 and not(a.freeze_topology or a.stabilize_at is not None)) or
        (a.stabilize_at is not None and (not 0<=a.stabilize_at<a.steps or a.echo_confidence or a.echo_prune or
            (a.refine_steps is not None and any(s>=a.stabilize_at for s in a.refine_steps)))) or
        (a.echo_prune and not(a.echo_confidence and a.freeze_topology and a.resume_run and a.support_mode=='surface')) or
        ((a.resume_run is None)!=(a.resume_step is None)) or
        (a.resume_step is not None and not 0<=a.resume_step<a.steps) or
        (a.bind_hanging_nodes and not(a.freeze_topology or a.stabilize_at is not None)) or
        (a.bind_hanging_nodes and a.support_mode!='surface') or
        (a.face_mode=='patch' and a.support_mode!='surface') or
        (a.support_mode=='surface' and a.prune_every==0) or
        ((a.face_normal_weight or a.face_density_weight) and a.support_mode!='surface') or
        (a.refine_steps is not None and (a.refine_steps!=sorted(set(a.refine_steps)) or
            any(not 0<s<a.steps for s in a.refine_steps) or a.initial_level+len(a.refine_steps)>16)) or
        (a.max_train_scans is not None and a.max_train_scans<=0)):
        p.error('Invalid geometry budget or regularization settings')
    return a


def geometry_metadata(source, calibration, preview, prior=None):
    """Range is measured from the LiDAR origin, independent of camera visibility."""
    previous = prior['preparation'] if prior is not None else {}
    full = (previous.get('scan_scope') == 'full_capture' if prior is not None else
            yaml.safe_load(Path(calibration).read_text()).get('capture_family') == 'replica')
    meta = capture_metadata(source, calibration, camera_pose_path=preview, all_lidar_scans=full)
    # A resumed octree and its optimizer were built for the original ray set.
    meta['preparation']['max_range'] = previous.get('max_range', 30.0)
    return meta


def main(argv=None,*,formal=False):
    a=options(argv,formal=formal)
    if a.dry_run:print(json.dumps(vars(a),default=str,indent=2));return
    if a.resume_run is not None:a.resume_run=a.resume_run.resolve()
    provenance=prepare()
    if not list((UPSTREAM/'cuda/svraster_cuda').glob('_C*.so')):raise RuntimeError('Build native GeoSVR CUDA first')
    out=(a.output_dir or ROOT/'output/EasyColor'/a.sequence/datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')).resolve()
    out.mkdir(parents=True,exist_ok=False)
    from src.dataloader.pose_inputs import camera_table, initial_camera_file
    preview=initial_camera_file(a.capture_root/a.sequence,a.calibration,a.preview_pose,out)
    prior = None
    if a.resume_run is not None:
        source=a.resume_run.resolve();prior=json.loads((source/'input_manifest.json').read_text())
    meta=geometry_metadata(a.capture_root/a.sequence,a.calibration,preview,prior)
    camera_table(preview, meta['frames'])  # Validate preview poses before building the LiDAR field.
    if a.resume_run is not None:
        for key in ('trajectory_sha256','calibration_sha256','source'):
            if meta[key]!=prior[key]:raise ValueError('Resume input mismatch: '+key)
        for kind in ('model','optim'):
            path=source/'geosvr/checkpoints'/f'iter{a.resume_step:06d}_{kind}.pt'
            if not path.is_file():raise FileNotFoundError(path)
    record=dict(status='starting',experiment='Native GeoSVR LiDAR-only density',output=str(out),
        settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
        steps=a.steps,checkout=str(UPSTREAM),cuda_path=str(UPSTREAM/'cuda'),
        preview_pose=str(preview),camera_pose_optimization=False,lidar_pose_optimization=False,
        sh_optimization=False,image_losses=False,monocular_priors=False,appearance='Constant SH0; frozen',
        initialization='Fresh training-LiDAR occupied cells plus neighbor cells; no learned checkpoint',provenance=provenance)
    record['geometry_profile']=a.profile
    record['lidar_range_m']=[meta['preparation'][k] for k in ('min_range','max_range')]
    record['configuration']={path:hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in a.config_files}
    record['implementation_sha256']={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in
        ('src/pure_geometry_training.py','src/pure_geometry_worker.py','src/initial_voxel_preview.py','src/dataloader/lidar_rays.py','src/geometry_schedule.py','src/checkpoint_retention.py','src/pure_geometry_helpers.py','src/pure_geometry_regularizers.py','src/aggregated_surface_normals.py','src/progressive_geometry.py','src/surface_geometry_constraints.py','src/surface_field_regularization.py','src/lidar_echo_confidence.py','src/lidar_geometry.py')}
    if a.resume_run is not None:
        checkpoint=a.resume_run.resolve()/'geosvr/checkpoints'/f'iter{a.resume_step:06d}_model.pt'
        record['resume']=dict(source=str(a.resume_run.resolve()),step=a.resume_step,
            checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),optimizer='Restore original native Adam state',
            sampling='Identical newly shuffled ray stream for all continuation arms')
        record['initialization']='Native density and optimizer checkpoint continuation'
    save(out/'input_manifest.json',meta);save(out/'run.json',record)
    command=[str(a.geosvr_python),'-u',str(ROOT/'src/pure_geometry_worker.py'),str(out)]
    print(f'Output: {out}',flush=True)
    def stop(signum,frame):raise KeyboardInterrupt('User stopped pure geometry training')
    signal.signal(signal.SIGTERM,stop)
    try:
        with logged_worker(command, out/'train.log', cwd=UPSTREAM, env=geometry_environment(record)) as process:
            record.update(status='running',training_pid=process.pid,command=command);save(out/'run.json',record)
    except BaseException as error:
        record=json.loads((out/'run.json').read_text());record.update(status='stopped' if isinstance(error,KeyboardInterrupt) else 'failed',error=str(error));save(out/'run.json',record)
        raise
