"""Run the unmodified official GeoSVR trainer on a prepared EasyColor export."""
import argparse
from datetime import datetime
import importlib.metadata
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from time import perf_counter
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = ROOT/'third_party/GeoSVR'


def save(path, report):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(report, indent=2)+'\n')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    report_path = run/'run.json'
    report = json.loads(report_path.read_text())
    if report['status'] != 'prepared':
        raise ValueError('Expected a prepared run; refusing to overwrite an existing training run')
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=OFFICIAL, text=True).strip()
    if commit != report['commit']:
        raise ValueError('Official repository commit differs from the prepared manifest')
    subprocess.run(['git', 'diff', '--exit-code'], cwd=OFFICIAL, check=True)
    command = [sys.executable, '-u', 'train.py', '--cfg_files', 'cfg/mipnerf360_mesh.yaml',
               '--source_path', str(run/'input'), '--model_path', str(run/'geosvr'),
               '--res_downscale', '1.0', '--bound_mode', 'camera_median', '--n_iter', '20000',
               '--pg_view_every', '1000', '--checkpoint_iterations', '5000', '10000', '15000']
    env = os.environ.copy()
    env.update(PYTHONPATH=str(OFFICIAL/'cuda'),
               HF_HOME=str(OFFICIAL/'.cache/huggingface'), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               CUDA_VISIBLE_DEVICES='0', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2',
               PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    (run/'official_command.txt').write_text(shlex.join(command)+'\n')
    report.update(status='starting', supervisor_pid=os.getpid(), command=command,
                  python=sys.executable, official_source_modified=False,
                  started_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
                  dependencies={name:importlib.metadata.version(name) for name in ('torch', 'torchvision', 'transformers', 'numpy')})
    save(report_path, report)
    started = perf_counter()
    try:
        with (run/'train.log').open('w') as log:
            process = subprocess.Popen(command, cwd=OFFICIAL, env=env, stdout=log, stderr=subprocess.STDOUT)
            report.update(status='running', training_pid=process.pid)
            save(report_path, report)
            result = process.wait()
        report.update(status='complete' if result == 0 else 'failed', returncode=result)
    except BaseException as error:
        report.update(status='failed', error=str(error))
        raise
    finally:
        report.update(seconds=perf_counter()-started,
                      finished_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat())
        save(report_path, report)


if __name__ == '__main__':
    main()
