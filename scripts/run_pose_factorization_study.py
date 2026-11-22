"""Run the camera-only factorization in full GeoSVR training and compare it."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-run',type=Path,required=True)
    parser.add_argument('--after-control',type=Path,help='Wait for the matched frozen-field control to finish first')
    parser.add_argument('--parameterization',choices=('extrinsic-body','extrinsic-time'),default='extrinsic-body')
    parser.add_argument('--time-shift-bound',type=float,default=1.)
    parser.add_argument('--time-step-bound',type=float,default=.1)
    parser.add_argument('--pose-safeguard',choices=('off','relative','validation','both'),default='off')
    parser.add_argument('--pose-backend',choices=('pairwise','shared-surface'),default='pairwise')
    parser.add_argument('--pose-photo',choices=('gray','ncc'),default='gray')
    parser.add_argument('--camera-confidence',choices=('off','adaptive','hard'),default='off')
    parser.add_argument('--pose-update-policy',choices=('baseline','lookahead-rgb'),default=None)
    parser.add_argument('--ba-sampling',choices=('baseline','rendered-depth','lidar-supported'),default=None)
    parser.add_argument('--ba-sh-weight',type=float,default=None)
    parser.add_argument('--color-layout',choices=('voxel','corner','corner_sh0'),
                        help='Explicit color-representation control; otherwise inherit reference')
    parser.add_argument('--additional-run',nargs=2,action='append',default=[],metavar=('LABEL','PATH'))
    args=parser.parse_args()
    reference=args.reference_run.resolve();base=json.loads((reference/'run.json').read_text())
    args.pose_update_policy=args.pose_update_policy or base['settings'].get('pose_update_policy','baseline')
    args.ba_sampling=args.ba_sampling or base['settings'].get('ba_sampling','baseline')
    if args.ba_sh_weight is None:args.ba_sh_weight=base['settings'].get('sh_weight',.25)
    if not 0 <= args.ba_sh_weight < float('inf'):parser.error('BA SH weight must be finite and nonnegative')
    if (base['status']!='complete' or base['start_iteration']!=0 or
        base['settings'].get('pose_parameterization','camera') not in ('camera','extrinsic-body') or
        base.get('experiment_scope')=='frozen_field_pose_only'):
        parser.error('Expected a completed fresh free-camera training reference')
    parent=reference.parent;stamp=datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')
    path=parent/f'pose_factorization_full_study_{stamp}.json'
    report=dict(status='waiting' if args.after_control else 'starting',pid=os.getpid(),reference_run=str(reference),
        physical_lidar_trajectory='fixed',parameterization=args.parameterization,
        body_variables='Camera-only auxiliary copies' if args.parameterization=='extrinsic-body' else 'Fixed trajectory, independently sampled image times',
        additional_body_priors=args.pose_safeguard in ('relative','both'))
    report['pose_safeguard']=args.pose_safeguard
    report['pose_backend']=args.pose_backend
    report['pose_photo']=args.pose_photo
    report['camera_confidence']=args.camera_confidence
    report['pose_update_policy']=args.pose_update_policy
    report['ba_sampling']=args.ba_sampling
    report['ba_sh_weight']=args.ba_sh_weight
    report['color_layout']=args.color_layout or base['color_layout']
    def save():
        temp=path.with_suffix('.tmp');temp.write_text(json.dumps(report,indent=2)+'\n');temp.replace(path)
    def stop(signum,frame):raise KeyboardInterrupt('Study interrupted')
    signal.signal(signal.SIGTERM,stop)
    process=None;save();print('REPORT',path,flush=True)
    try:
        if args.after_control:
            while True:
                control=json.loads(args.after_control.read_text())
                if control['status']=='complete':break
                if control['status'] in ('failed','stopped'):raise RuntimeError('Frozen-field control did not complete')
                time.sleep(10)
        out=parent/datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')
        settings=base['settings'];meta=json.loads((reference/'input_manifest.json').read_text())
        capture=Path(base['source'])
        command=[sys.executable,'-u',str(ROOT/'run_svcolor.py'),'--sequence',capture.name,
            '--capture-root',str(capture.parent),'--calibration',meta['calibration_source'],
            '--initial-pose',base['initial_pose_source'],'--steps',str(base['training_updates']),
            '--output-dir',str(out),'--pose-parameterization',args.parameterization,'--pose-safeguard',args.pose_safeguard,
            '--pose-backend',args.pose_backend,
            '--pose-photo',args.pose_photo,
            '--camera-confidence',args.camera_confidence,
            '--pose-update-policy',args.pose_update_policy,
            '--ba-sampling',args.ba_sampling,
            '--ba-sh-weight',str(args.ba_sh_weight),
            '--camera-pixels',base.get('camera_pixels','legacy'),'--color-layout',report['color_layout']]
        for option in ('pose_start','pose_every','pose_stop_margin','lidar_weight','heldout_rounds','sh_warmup','sh_ramp','schedule'):
            if option in settings:command+=['--'+option.replace('_','-'),str(settings[option])]
        if settings.get('map_lr_decay') is not None:command+=['--map-lr-decay',str(settings['map_lr_decay'])]
        if args.parameterization=='extrinsic-time':
            command+=['--time-shift-bound',str(args.time_shift_bound),'--time-step-bound',str(args.time_step_bound)]
        report.update(status='training',candidate_run=str(out),command=command);save()
        process=subprocess.Popen(command,cwd=ROOT)
        report['launcher_pid']=process.pid;save()
        result=process.wait()
        if result:raise RuntimeError(f'Factorized camera training exited with code {result}')
        report['status']='comparing';save()
        compare=[sys.executable,str(ROOT/'scripts/compare_geosvr_schedule.py'),
                '--reference-run',str(reference),'--candidate-run',str(out),
                '--reference-label','Rendered-depth sampling + BA SH' if base['settings'].get('ba_sampling')=='rendered-depth' and base['settings'].get('sh_weight',.25)>0 else
                'Shared E + look-ahead RGB' if base['settings'].get('pose_update_policy')=='lookahead-rgb' else
                'Shared E + free pose' if base['settings'].get('pose_parameterization')=='extrinsic-body' else 'Direct camera poses',
                '--candidate-label','Rendered-depth sampling; no BA SH' if args.ba_sampling=='rendered-depth' and args.ba_sh_weight==0 else
                'LiDAR-supported BA sampling' if args.ba_sampling=='lidar-supported' else
                'Valid rendered-depth BA sampling' if args.ba_sampling=='rendered-depth' else
                'Look-ahead + RGB rollback' if args.pose_update_policy=='lookahead-rgb' else
                'Gross-error BA + hard whitelist' if args.camera_confidence=='hard' else
                'Confidence weighted map' if args.camera_confidence=='adaptive' else
                'Planar NCC BA' if args.pose_photo=='ncc' else
                'Corner SH0 + voxel higher SH' if report['color_layout']=='corner_sh0' else
                'Corner SH' if report['color_layout']=='corner' else
                'Shared voxel surface BA' if args.pose_backend=='shared-surface' else
                'Shared E + motion + check' if args.pose_safeguard=='both' else
                'Shared extrinsic + time offsets' if args.parameterization=='extrinsic-time' else 'Shared extrinsic + auxiliary poses',
                '--allow-pose-parameterization-change','--output-dir',str(out/'pose_parameterization_comparison')]
        if args.pose_safeguard!=base['settings'].get('pose_safeguard','off'):
            compare+=['--allow-pose-safeguard-change']
        if args.pose_backend!=base['settings'].get('pose_backend','pairwise'):
            compare+=['--allow-pose-backend-change']
        if report['color_layout']!=base['color_layout']:
            compare+=['--allow-color-layout-change']
        if args.pose_photo!=base['settings'].get('pose_photo','gray'):
            compare+=['--allow-pose-photo-change']
        if args.camera_confidence!=base['settings'].get('camera_confidence','off'):
            compare+=['--allow-camera-confidence-change']
        if args.pose_update_policy!=base['settings'].get('pose_update_policy','baseline'):
            compare+=['--allow-pose-update-policy-change']
        if args.ba_sampling!=base['settings'].get('ba_sampling','baseline'):
            compare+=['--allow-ba-sampling-change']
        if args.ba_sh_weight!=base['settings'].get('sh_weight',.25):
            compare+=['--allow-ba-sh-weight-change']
        for label,extra in args.additional_run:compare+=['--additional-run',label,str(Path(extra).resolve())]
        with (out/'pose_factorization_comparison.log').open('w') as log:
            subprocess.run(compare,
                cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        report.update(status='complete',comparison=str(out/'pose_parameterization_comparison/summary.json'))
    except BaseException as error:
        if process is not None and process.poll() is None:
            process.terminate()
            try:process.wait(timeout=20)
            except subprocess.TimeoutExpired:process.kill();process.wait()
        report.update(status='stopped' if isinstance(error,KeyboardInterrupt) else 'failed',error=str(error));raise
    finally:save()


if __name__=='__main__':main()
