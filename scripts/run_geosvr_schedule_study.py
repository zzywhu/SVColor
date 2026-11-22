"""Direct coupled-schedule trial against the completed matched online-BA baseline."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.geosvr_recovery import training_lineage


def ensure_localization(run,rounds=12):
    """Append a separate matched query protocol; never replace original poses."""
    run=Path(run).resolve();record=json.loads((run/'run.json').read_text())
    if record['status']!='complete':raise ValueError(f'Field is not complete: {run}')
    directory=run/'heldout_convergence';path=directory/'summary.json'
    render_existing=False
    if path.exists():
        previous=json.loads(path.read_text())
        if (Path(previous['source_run']).resolve()!=run or rounds not in previous['budgets'] or
            previous.get('sampling','resample')!='resample' or not previous['train_poses_unchanged'] or
            not previous['frozen_scene_version_counters_unchanged']):
            raise ValueError(f'Incompatible existing localization snapshots: {directory}')
        images=directory/f'round_{rounds:02d}'/'heldout'
        complete=all((images/f'{frame:06d}.png').is_file() for frame in record['heldout_frames'])
        if previous.get('full_native_pngs') and complete:return
        render_existing=True
    elif directory.exists():
        raise ValueError(f'Incomplete diagnostic directory requires inspection: {directory}')
    environment=os.environ.copy()
    environment.update(PYTHONPATH=os.pathsep.join((record['cuda_path'],record['checkout'],str(ROOT))),
        OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',NUMBA_NUM_THREADS='8',CUDA_VISIBLE_DEVICES='0')
    command=[record['command'][0],str(ROOT/'scripts/check_heldout_convergence.py'),str(run)]
    if render_existing:command+=['--render-existing']
    else:command+=['--budgets','4',str(rounds)]
    with (run/f'localization_round{rounds}.log').open('w') as log:
        subprocess.run(command,cwd=record['checkout'],env=environment,stdout=log,stderr=subprocess.STDOUT,check=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-run',type=Path,default=ROOT/'output/EasyColor/Campus_obj/20261120_173650')
    ablations=('slow_ba','sh_warmup','no_recovery','single_prune','mixed_sh','camera_pixels','no_lidar')
    parser.add_argument('--variant',choices=('coupled','early_ba',*ablations),default='coupled')
    parser.add_argument('--additional-run',nargs=2,action='append',default=[],metavar=('LABEL','PATH'))
    parser.add_argument('--resume-run',type=Path,help='Recover an interrupted instance of this exact study from its complete checkpoint')
    parser.add_argument('--load-iteration',type=int,default=10000)
    parser.add_argument('--localization-rounds',type=int,choices=(12,),help='Append matched twelve-round evaluation to both arms after the original comparison')
    args=parser.parse_args()
    reference=args.reference_run.resolve();baseline=json.loads((reference/'run.json').read_text())
    if baseline['status']!='complete' or baseline['color_layout'] not in ('voxel','corner','corner_sh0'):
        raise ValueError('Expected completed GeoSVR BA baseline')
    if baseline['final_iteration']!=baseline['schedule_steps']:
        raise ValueError('Full schedule ablations require a completed full schedule budget')
    reference_lineage=training_lineage(reference,baseline)
    budget=baseline['final_iteration']
    if args.resume_run:
        args.resume_run=args.resume_run.resolve()
        old=json.loads((args.resume_run.parent/f'geosvr_schedule_study_{args.resume_run.name}.json').read_text())
        if (old['variant']!=args.variant or Path(old['reference_run']).resolve()!=reference or
            Path(old['candidate_run']).resolve()!=args.resume_run or old['status']!='failed'):
            parser.error('Resume must reference a failed instance of the exact same study and baseline')
    if args.variant in ('no_recovery','single_prune') and baseline['settings'].get('schedule','legacy')!='coupled':
        parser.error('Single-factor ablations require --reference-run pointing to a completed coupled trial')
    stamp=datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')
    parent=ROOT/'output/EasyColor/Campus_obj';out=parent/stamp
    path=parent/f'geosvr_schedule_study_{stamp}.json'
    variants=dict(
        coupled=('Coupled BA500',[],
            'Earlier BA with complete map recovery, fresh structure statistics and delayed irreversible adaptation'),
        early_ba=('Early BA only',['--pose-start','1000','--pose-every','500','--pose-stop-margin','3000'],
            'Earlier and more frequent BA alone, retaining all native topology and learning-rate rules'),
        slow_ba=('BA1000',['--pose-every','1000'],
            'Change only BA interval from500 to1000, retaining the reference map and pose-start/stop policy'),
        sh_warmup=('Delayed higher SH',['--sh-warmup','5000','--sh-ramp','1000'],
            'Delay higher SH while preserving the coupled pose/topology policy and final degree3 capacity'),
        no_recovery=('Recovery off',['--map-recovery','none'],
            'Remove only pose-dependent map recovery; retain pose cadence, topology windows and pruning confirmation rule'),
        single_prune=('Single prune check',['--prune-confirmations','1'],
            'Require one low-weight observation instead of two; retain coverage recovery, pose and topology windows'),
        mixed_sh=('Corner SH0',['--color-layout','corner_sh0'],
            'Change only SH0 storage to shared corners with spatial ray pose gradients; keep higher SH per voxel and preserve the reference schedule'),
        camera_pixels=('OpenCV ray centers',['--camera-pixels','opencv'],
            'Align native CUDA, analytic BA, PGSR depth geometry and raw cloud reprojection to OpenCV pixel indices; preserve the reference schedule'),
        no_lidar=('No LiDAR loss',['--lidar-weight','0'],
            'Remove only LiDAR range training loss, preserving raw camera inputs, pose factors, GeoSVR priors, split, schedule and image budget'))
    if args.variant=='slow_ba' and baseline['settings']['pose_every']!=500:
        parser.error('The BA1000 control requires a reference using a500-update minimum BA interval')
    label,extra,hypothesis=variants[args.variant]
    if args.variant in ablations:
        inherited=baseline['settings']
        extra=['--pose-start',str(inherited['pose_start']),
               '--pose-every',str(inherited['pose_every']),
               '--pose-stop-margin',str(inherited['pose_stop_margin']),
               '--sh-warmup',str(inherited.get('sh_warmup',0)),
               '--sh-ramp',str(inherited.get('sh_ramp',1000)),
               '--map-recovery',inherited.get('map_recovery','coverage'),
               '--prune-confirmations',str(inherited.get('prune_confirmations',2)),*extra]
        if inherited.get('map_lr_decay') is not None:
            extra=['--map-lr-decay',str(inherited['map_lr_decay']),*extra]
    schedule='legacy' if args.variant=='early_ba' else (baseline['settings'].get('schedule','legacy') if args.variant in ablations else 'coupled')
    command=[sys.executable,'-u',str(ROOT/'run_geosvr_ba.py'),'--schedule',schedule,'--color-layout',baseline['color_layout'],
        '--camera-pixels',baseline.get('camera_pixels','legacy'),
        '--steps',str(budget),'--initial-pose',baseline['initial_pose_source'],
        '--lidar-weight',str(baseline['settings']['lidar_weight']),'--output-dir',str(out),
        '--extra-checkpoints',str(budget-2000),*extra]
    if args.resume_run:
        command=[sys.executable,'-u',str(ROOT/'run_geosvr_ba.py'),
            '--reference-run',str(args.resume_run),'--load-iteration',str(args.load_iteration),'--restore-state',
            '--extra-checkpoints',str(budget-2000),'--output-dir',str(out)]
    report=dict(status='running',reference_run=str(reference),candidate_run=str(out),command=command,
        variant=args.variant,hypothesis=hypothesis,additional_runs=args.additional_run,
        recovered_prefix=str(args.resume_run) if args.resume_run else None,
        recovered_iteration=args.load_iteration if args.resume_run else None,
        effective_training_budget=budget,reference_lineage=reference_lineage,
        cancelled_control='User explicitly cancelled fixed-final-pose retraining; it is not run')
    def save():
        temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(report,indent=2)+'\n');temporary.replace(path)
    save();print('Study:',path,flush=True)
    try:
        subprocess.run(command,cwd=ROOT,check=True)
        report['status']='comparing';save()
        comparison=[sys.executable,str(ROOT/'scripts/compare_geosvr_schedule.py'),
                '--reference-run',str(reference),'--candidate-run',str(out),
                '--reference-label',f"{baseline['settings'].get('schedule','legacy').capitalize()} BA{baseline['settings']['pose_every']}",
                '--candidate-label',label,
                *(['--allow-color-layout-change'] if args.variant=='mixed_sh' else []),
                *(['--allow-camera-pixels-change'] if args.variant=='camera_pixels' else []),
                *(['--allow-lidar-weight-change'] if args.variant=='no_lidar' else []),
                *(['--allow-restored-prefix'] if args.resume_run or baseline['start_iteration'] else []),
                *[value for pair in args.additional_run for value in ('--additional-run',*pair)]]
        with (out/'schedule_comparison.log').open('w') as log:
            subprocess.run(comparison,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        report['summary']=str(out/'schedule_comparison/summary.json')
        if args.localization_rounds:
            report['status']='localizing';save()
            for run in (reference,out,*[Path(path) for _,path in args.additional_run]):
                ensure_localization(run,args.localization_rounds)
            report['status']='comparing_localization';save()
            with (out/f'schedule_comparison_round{args.localization_rounds}.log').open('w') as log:
                subprocess.run([*comparison,'--localization-rounds',str(args.localization_rounds)],cwd=ROOT,
                    stdout=log,stderr=subprocess.STDOUT,check=True)
            report['summary_round12']=str(out/'schedule_comparison_round12/summary.json')
        report['status']='complete'
    except BaseException as error:
        report.update(status='failed',error=str(error));raise
    finally:save()


if __name__=='__main__':main()
