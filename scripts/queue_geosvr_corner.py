"""After the active control finishes: check corner CUDA, smoke-test, train and compare."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from zoneinfo import ZoneInfo
import torch

ROOT = Path(__file__).resolve().parents[1]
WORKER = '/home/zzy/anaconda3/envs/geosvr/bin/python'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--after',type=Path,required=True)
    parser.add_argument('--state',type=Path,required=True)
    parser.add_argument('--voxel-run',type=Path,help='Reuse an already completed valid matched voxel-SH BA run')
    parser.add_argument('--color-layout',choices=('corner','corner_sh0'),default='corner')
    args = parser.parse_args()
    args.after,args.state = args.after.resolve(),args.state.resolve()
    state = dict(status='waiting',after=str(args.after.resolve()),supervisor_pid=os.getpid(),color_layout=args.color_layout)
    def save():
        tmp = args.state.with_suffix('.tmp')
        tmp.write_text(json.dumps(state,indent=2)+'\n')
        tmp.replace(args.state)
        print(json.dumps(state),flush=True)
    save()
    try:
        while True:
            preceding = json.loads(args.after.read_text())
            if preceding['status'] == 'failed':
                raise RuntimeError('Preceding comparison failed; corner run was not started')
            if preceding['status'] == 'complete':
                break
            time.sleep(30)
        if args.voxel_run:
            baseline = args.voxel_run.resolve()
        elif 'arms' in preceding:
            baseline = Path(preceding['arms']['joint_ba']['output'])
        else:
            baseline = Path(preceding['voxel_run'])
        reference_corner = None
        if args.color_layout=='corner_sh0':
            reference_corner = Path(preceding['corner_run'])
            state['reference_corner_run'] = str(reference_corner)
        baseline_record = json.loads((baseline/'run.json').read_text())
        checkpoint = baseline/'geosvr/checkpoints'/f"iter{baseline_record['final_iteration']:06d}_model.pt"
        parameters = torch.load(checkpoint,map_location='cpu',weights_only=False)
        bad = {name:int((~torch.isfinite(parameters[name])).sum()) for name in ('_geo_grid_pts','_sh0','_shs')}
        del parameters
        repair_baseline = any(bad.values())
        state['preceding_nonfinite_parameters'] = bad
        checkout = ROOT/'third_party'/('GeoSVR_Mixed' if args.color_layout=='corner_sh0' else 'GeoSVR_Corner')
        env = os.environ.copy()
        env.update(PYTHONPATH=os.pathsep.join(map(str,(checkout/'cuda',checkout,ROOT))),
            OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',NUMBA_NUM_THREADS='8',
            CUDA_HOME='/usr/local/cuda-11.8',PATH='/usr/local/cuda-11.8/bin:'+env.get('PATH',''),
            PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
        state.update(status='checking',voxel_run=str(baseline))
        save()
        with args.state.with_suffix('.checks.log').open('w') as log:
            subprocess.run([WORKER,str(ROOT/'scripts/check_geosvr_corner.py'),'--output',str(args.state.with_suffix('.checks.json')),
                            '--color-layout',args.color_layout],
                           cwd=checkout,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        state['status'] = 'smoke_testing'
        save()
        smoke = Path(tempfile.mkdtemp(prefix='geosvr_corner_smoke_'))/'run'
        subprocess.run([sys.executable,'-u',str(ROOT/'run_geosvr_ba.py'),'--color-layout',args.color_layout,
            '--steps','20','--schedule-steps','20000','--pose-start','1','--pose-every','5',
            '--pose-stop-margin','0','--skip-evaluation','--output-dir',str(smoke)],cwd=ROOT,check=True)
        state['smoke_run'] = str(smoke)
        parent = ROOT/'output/EasyColor/Campus_obj'
        settings = baseline_record['settings']
        common = [sys.executable,'-u',str(ROOT/'run_geosvr_ba.py'),
            '--steps',str(baseline_record['training_updates']),
            '--initial-pose',baseline_record['initial_pose_source'],
            '--lidar-weight',str(settings['lidar_weight']),'--pose-start',str(settings['pose_start']),
            '--pose-every',str(settings['pose_every']),'--pose-stop-margin',str(settings['pose_stop_margin'])]
        # The old BA can be invalid if its PyTorch exponential branch overflowed.
        # Rebuild it from raw inputs using the safe, mathematically identical activation.
        if repair_baseline:
            baseline = parent/datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')
            command = [*common,'--color-layout','voxel','--output-dir',str(baseline)]
            state.update(status='repairing_voxel_baseline',voxel_run=str(baseline),command=command)
            save()
            subprocess.run(command,cwd=ROOT,check=True)
        out = parent/datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')
        command = [*common,'--color-layout',args.color_layout,'--output-dir',str(out)]
        state.update(status='training',corner_run=str(out),command=command)
        if args.color_layout=='corner_sh0':
            state['mixed_run'] = str(out)
        save()
        subprocess.run(command,cwd=ROOT,check=True)
        state['status'] = 'evaluating_comparison'
        save()
        comparison = [WORKER,str(ROOT/'scripts/compare_geosvr_sh.py'),'--voxel-run',str(baseline),
            '--corner-run',str(reference_corner or out)]
        if reference_corner:
            comparison += ['--mixed-run',str(out)]
        with args.state.with_suffix('.comparison.log').open('w') as log:
            subprocess.run(comparison,cwd=checkout,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        state.update(status='complete',summary=str(out/'sh_comparison/summary.json'))
    except BaseException as error:
        state.update(status='failed',error=str(error))
        raise
    finally:
        save()


if __name__ == '__main__':
    main()
