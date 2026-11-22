"""Run matched SVColor geometry ablations, then evaluate their common LiDAR support."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sequence', default='Campus')
    parser.add_argument('--steps', type=int, default=30000)
    parser.add_argument('--geometry-from', type=int, default=4000)
    parser.add_argument('--modes', nargs='+', choices=('off', 'surface', 'multiview'),
                        default=['off', 'surface', 'multiview'])
    parser.add_argument('--manifest', type=Path, required=True)
    args = parser.parse_args()
    environment = dict(os.environ, NUMBA_NUM_THREADS='8', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2',
                       PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    records = json.loads(args.manifest.read_text()) if args.manifest.is_file() else []
    records = [row for row in records if row['status'] == 'complete']
    for mode in args.modes:
        if any(row['mode'] == mode and row['status'] == 'complete' for row in records):
            continue
        timestamp = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')
        out = ROOT / 'output/EasyColor' / args.sequence / timestamp
        out.mkdir(parents=True)
        command = [sys.executable, '-u', str(ROOT / 'run_svcolor.py'), '--sequence', args.sequence,
                   '--scene-steps', str(args.steps), '--geometry-regularization', mode,
                   '--geometry-from', str(args.geometry_from), '--output-dir', str(out)]
        record = dict(mode=mode, output=str(out), status='running')
        records.append(record)
        args.manifest.write_text(json.dumps(records, indent=2) + '\n')
        with (out / 'training.log').open('w') as log:
            code = subprocess.run(command, cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT).returncode
        record['status'] = 'complete' if code == 0 else 'failed'
        args.manifest.write_text(json.dumps(records, indent=2) + '\n')
        print(json.dumps(record), flush=True)
        if code:
            raise SystemExit(code)


if __name__ == '__main__':
    main()
