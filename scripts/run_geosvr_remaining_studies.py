"""Execute the remaining three declared single-factor controls on one GPU."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from time import sleep
from zoneinfo import ZoneInfo

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_geosvr_schedule_study import ensure_localization


def process_identity(pid):
    """Linux process start ticks prevent confusing a reused PID with our job."""
    try:
        fields=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
        return None if fields[0]=='Z' else fields[19]
    except FileNotFoundError:return None


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--after-study',type=Path,required=True)
    parser.add_argument('--after-pid',type=int,required=True)
    parser.add_argument('--reference-run',type=Path,required=True)
    parser.add_argument('--recovery-reference',type=Path,required=True)
    args=parser.parse_args()
    reference=args.reference_run.resolve();recovery=args.recovery_reference.resolve()
    for run in (reference,recovery):
        if json.loads((run/'run.json').read_text())['status']!='complete':
            parser.error(f'Reference is not complete: {run}')
    prerequisite=json.loads(args.after_study.read_text())
    identity=process_identity(args.after_pid)
    if prerequisite['status']!='complete' and identity is None:
        parser.error('Prerequisite process is absent; inspect its terminal state before launching')
    stamp=datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')
    path=reference.parent/f'geosvr_remaining_studies_{stamp}.json'
    report=dict(status='waiting',pid=os.getpid(),after_study=str(args.after_study.resolve()),
        after_pid=args.after_pid,after_process_start_ticks=identity,
        jobs=[],planned=[dict(variant=variant,reference=str(run)) for variant,run in
            (('slow_ba',reference),('mixed_sh',reference),('no_recovery',recovery))],
        protocol='Sequential single-factor controls, fixed references and20k native budgets; retain original four-round evaluation and append matched twelve-round evaluation. No automatic retries.')
    active=None

    def save():
        temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(report,indent=2)+'\n');temporary.replace(path)

    def stop(signum,frame):
        raise KeyboardInterrupt(f'Stopped by signal {signum}')

    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    save();print('Remaining study:',path,flush=True)
    try:
        while True:
            prerequisite=json.loads(args.after_study.read_text())
            if prerequisite['status']=='complete':break
            if prerequisite['status']=='failed':raise RuntimeError('Prerequisite study failed; remaining training not started')
            if process_identity(args.after_pid)!=identity:
                # A final atomic report update may accompany process teardown.
                prerequisite=json.loads(args.after_study.read_text())
                if prerequisite['status']=='complete':break
                raise RuntimeError('Prerequisite process ended without a completed study; no restart attempted')
            sleep(10)
        after=Path(prerequisite['candidate_run']).resolve()
        report.update(status='evaluating_prerequisite',prerequisite_run=str(after));save()
        for run in (reference,after):ensure_localization(run,12)
        command=[sys.executable,str(ROOT/'scripts/compare_geosvr_schedule.py'),
            '--reference-run',str(reference),'--candidate-run',str(after),
            '--reference-label','LiDAR range loss','--candidate-label','No range loss',
            '--allow-lidar-weight-change','--allow-restored-prefix','--localization-rounds','12']
        with (after/'schedule_comparison_round12.log').open('w') as log:
            subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        report['prerequisite_summary_round12']=str(after/'schedule_comparison_round12/summary.json');save()
        for plan in report['planned']:
            command=[sys.executable,'-u',str(ROOT/'scripts/run_geosvr_schedule_study.py'),
                '--variant',plan['variant'],'--reference-run',plan['reference'],'--localization-rounds','12']
            active=subprocess.Popen(command,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                text=True,bufsize=1,start_new_session=True)
            job=dict(plan,status='running',pid=active.pid,command=command)
            report['jobs'].append(job);report['status']='running';save()
            for line in active.stdout:
                print(line,end='',flush=True)
                if line.startswith('Study: '):
                    job['study']=line.removeprefix('Study: ').strip();save()
            result=active.wait();active=None
            if result:raise RuntimeError(f"Control {plan['variant']} failed with code {result}; no next training started")
            study=json.loads(Path(job['study']).read_text())
            if study['status']!='complete' or not Path(study['summary_round12']).is_file():
                raise RuntimeError('Control did not complete its matched twelve-round comparison')
            job.update(status='complete',run=study['candidate_run'],summary=study['summary'],
                summary_round12=study['summary_round12']);save()
        report['status']='complete'
    except KeyboardInterrupt as error:
        report.update(status='stopped',error=str(error))
    except BaseException as error:
        report.update(status='failed',error=str(error));raise
    finally:
        if active is not None and active.poll() is None:
            os.killpg(active.pid,signal.SIGTERM)
            try:active.wait(timeout=15)
            except subprocess.TimeoutExpired:os.killpg(active.pid,signal.SIGKILL)
        save()


if __name__=='__main__':main()
