"""Evaluate an existing run when only historical reference reports survive.

Never starts training or fabricates reference poses/models/common pixel masks.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.append(str(ROOT))


def save(path,data):
    temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(data,indent=2)+'\n');temporary.replace(path)


def evaluate_focus(run,output,frames):
    import numpy as np
    from src.dataloader.pose_inputs import camera_table
    from src.shared_svraster_eval import evaluate_lidar_reprojections
    record=json.loads((run/'run.json').read_text());meta=json.loads((run/'input_manifest.json').read_text())
    train=np.setdiff1d(record['train_frames'],frames)
    report=evaluate_lidar_reprojections(output,meta,train,np.asarray(frames),
        dict(easycolor_initial=camera_table(run/'pose_init.txt',meta['frames']),
             candidate=camera_table(run/'pose_final.txt',meta['frames'])),labels={'candidate':'Random sampling; no BA SH'})
    report.update(query_frames=frames,excluded_from_coloring=frames,coloring_frame_count=len(train),
        diagnostic_only=True,field_updates=0,pose_files_unchanged=True,
        scope='Candidate versus initial only; unavailable reference poses are not reconstructed')
    save(output/'summary.json',report)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--historical-report',type=Path)
    parser.add_argument('--study',type=Path)
    parser.add_argument('--focus-only',action='store_true')
    parser.add_argument('--frames',type=int,nargs='+',default=[88,94,*range(175,186),288,301,385])
    args=parser.parse_args();run=args.run.resolve();out=run/'pose_parameterization_comparison';out.mkdir(exist_ok=True)
    if args.focus_only:
        focus=out/'outlier_reprojection';focus.mkdir(exist_ok=False)
        evaluate_focus(run,focus,args.frames);return
    if args.historical_report is None or args.study is None:parser.error('Historical report and study are required')
    from src.geosvr_training import worker_environment
    progress=dict(status='waiting',run=str(run),training_launches=0)
    save(out/'finalization.json',progress)
    try:
        while True:
            record=json.loads((run/'run.json').read_text())
            if record['status']=='complete':break
            if record['status'] in ('failed','stopped','interrupted','evaluation_failed'):
                raise RuntimeError('Run did not complete: '+record['status'])
            time.sleep(10)
        progress['status']='focused_reprojection';save(out/'finalization.json',progress)
        command=[record['command'][0],'-u',str(Path(__file__).resolve()),'--run',str(run),'--focus-only',
            '--frames',*[str(i) for i in args.frames]]
        with (run/'outlier_reprojection.log').open('w') as log:
            subprocess.run(command,cwd=record['checkout'],env=worker_environment(record),stdout=log,stderr=subprocess.STDOUT,check=True)
        historical=json.loads(args.historical_report.read_text());evaluation=json.loads((run/'evaluation.json').read_text())
        result=dict(status='complete',candidate_run=str(run),reference_run=historical['runs']['legacy_schedule'],
            reference_artifacts='Original directory missing; report-only reference, no recreated poses or model',
            paired_common_mask_comparison_available=False,
            reference_rendering=historical['heldout_rendering']['legacy_schedule'],candidate_rendering=evaluation['rendering'],
            reference_reprojection_psnr_own_db=historical['reprojection']['metrics']['legacy_schedule_psnr_own_db'],
            candidate_reprojection_psnr_own_db=evaluation['pose_reprojection']['metrics']['candidate_psnr_own_db'],
            reprojection_comparison_scope='Separate own masks; cannot interpret as a paired common-mask improvement',
            focused_reprojection=json.loads((out/'outlier_reprojection/summary.json').read_text()),
            ba_sh_weight=record['settings']['sh_weight'],ba_sampling=record['settings']['ba_sampling'])
        save(out/'historical_reference_summary.json',result)
        study=json.loads(args.study.read_text());study.update(status='complete',summary=str(out/'historical_reference_summary.json'));save(args.study,study)
        state_path=ROOT/'TASK_STATE.json';state=json.loads(state_path.read_text())
        if state.get('active_run',{}).get('output')==str(run):
            state['active_run'].update(status='complete',last_observed_iteration=record['final_iteration'])
            state['random_sampling_no_sh_comparison'].update(status='complete',summary=str(out/'historical_reference_summary.json'))
            save(state_path,state)
        progress.update(status='complete',summary=str(out/'historical_reference_summary.json'));save(out/'finalization.json',progress)
    except BaseException as error:
        progress.update(status='failed',error=str(error));save(out/'finalization.json',progress)
        study=json.loads(args.study.read_text());study.update(status='failed',error=str(error));save(args.study,study)
        raise


if __name__=='__main__':main()
