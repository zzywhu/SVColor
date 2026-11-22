"""Matched map-LR tails from one complete native model/optimizer/BA checkpoint."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo

import yaml
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.geosvr_recovery import training_lineage


def digest(path):
    hasher=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(8<<20),b''):
            hasher.update(block)
    return hasher.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-run',type=Path,required=True)
    parser.add_argument('--tail-steps',type=int,default=2000)
    args=parser.parse_args()
    reference=args.reference_run.resolve()
    source=json.loads((reference/'run.json').read_text())
    if source['status']!='complete' or source['final_iteration']!=source['schedule_steps']:
        parser.error('Expected a completed full-budget reference with verified complete-state ancestry')
    lineage=training_lineage(reference,source)
    if not 1000<args.tail_steps<source['final_iteration']:
        parser.error('Tail must cover more than1000 updates and be shorter than the full budget')
    start=source['final_iteration']-args.tail_steps
    if source['settings']['pose_stop_margin']<args.tail_steps:
        parser.error('The tail must start after the reference camera-BA cutoff')
    config=yaml.safe_load((reference/'geosvr/config.yaml').read_text())
    multiplier=config['optimizer']['lr_decay_mult']
    if not 0<multiplier<1:
        parser.error('Reference must use an actual LR decay multiplier strictly between0 and1')
    decay_steps=([source['schedule_steps']-1000] if source['settings']['schedule']=='coupled'
                 else config['optimizer']['lr_decay_ckpt'])
    if not any(start<step<=source['final_iteration'] for step in decay_steps):
        parser.error('No reference LR drop lies in the requested suffix')
    checkpoints={suffix:reference/'geosvr/checkpoints'/f'iter{start:06d}_{suffix}.pt'
                 for suffix in ('model','optim','svcolor')}
    for path in checkpoints.values():
        if not path.is_file():parser.error(f'Missing complete recovery checkpoint: {path}')
    prefix=torch.load(checkpoints['svcolor'],map_location='cpu',weights_only=False)
    if 'optimizer_lrs' not in prefix:
        parser.error('LR study requires a sidecar with saved optimizer learning rates')
    if source['settings']['schedule']=='coupled' and prefix['schedule']['lr_decayed']:
        parser.error('The shared prefix already applied the map LR drop')
    stamp=datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')
    report_path=reference.parent/f'geosvr_lr_study_{stamp}.json'
    report=dict(status='running',reference_run=str(reference),prefix_iterations=start,
        tail_iterations=args.tail_steps,effective_total_iterations=source['final_iteration'],
        reference_lineage=lineage,
        checkpoint_sha256={suffix:digest(path) for suffix,path in checkpoints.items()},
        prefix_optimizer_lrs=prefix['optimizer_lrs'],
        hypothesis='Change only the map learning-rate multiplier in the shared final suffix. Both arms restore model, SparseAdam, cameras, sampler, schedule and global RNG; train cameras remain fixed after the same BA prefix.',
        timing_scope='Both suffix costs are reported; the shared prefix was computed once. Not full independent training runtime.',arms={})

    def save():
        temporary=report_path.with_suffix('.tmp')
        temporary.write_text(json.dumps(report,indent=2)+'\n');temporary.replace(report_path)

    save();print('Study:',report_path,flush=True)
    try:
        for name,factor in (('native_decay',multiplier),('no_decay',1.)):
            out=reference.parent/datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')
            command=[sys.executable,'-u',str(ROOT/'run_geosvr_ba.py'),
                '--reference-run',str(reference),'--load-iteration',str(start),'--restore-state',
                '--map-lr-decay',str(factor),'--output-dir',str(out)]
            report['arms'][name]=dict(status='running',output=str(out),multiplier=factor,command=command)
            save();subprocess.run(command,cwd=ROOT,check=True)
            record=json.loads((out/'run.json').read_text())
            if (record['prefix_run']!=str(reference) or record['start_iteration']!=start or
                record['final_iteration']!=source['final_iteration'] or not record['restored_training_state']):
                raise ValueError('Tail did not preserve the declared complete prefix')
            for suffix,original in checkpoints.items():
                loaded=out/'geosvr/checkpoints'/original.name
                if loaded.stat().st_ino!=original.stat().st_ino or loaded.stat().st_dev!=original.stat().st_dev:
                    raise ValueError(f'Tail {name} did not hardlink the identical source {suffix}')
            final=torch.load(out/'geosvr/checkpoints'/f"iter{source['final_iteration']:06d}_svcolor.pt",
                             map_location='cpu',weights_only=False)
            # Train cameras must be identical across the shared fixed-camera tail.
            np.testing.assert_array_equal(np.asarray(final['poses'])[source['train_frames']],
                                          np.asarray(prefix['poses'])[source['train_frames']])
            drops=sum(start<step<=source['final_iteration'] for step in decay_steps)
            for before,after in zip(prefix['optimizer_lrs'],final['optimizer_lrs']):
                if before['name']!=after['name']:raise ValueError('Optimizer group order changed')
                np.testing.assert_allclose(after['lr'],before['lr']*factor**drops,rtol=1e-10,atol=0)
            report['arms'][name]['final_optimizer_lrs']=final['optimizer_lrs']
            report['arms'][name]['train_poses_unchanged']=True
            report['arms'][name]['status']='complete';save()
        report['status']='comparing';save()
        first=Path(report['arms']['native_decay']['output'])
        second=Path(report['arms']['no_decay']['output'])
        with (second/'schedule_comparison.log').open('w') as log:
            subprocess.run([sys.executable,str(ROOT/'scripts/compare_geosvr_schedule.py'),
                '--reference-run',str(first),'--candidate-run',str(second),
                '--reference-label',f'LR x{multiplier:g}','--candidate-label','No LR drop'],
                cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        report.update(status='complete',summary=str(second/'schedule_comparison/summary.json'))
    except BaseException as error:
        report.update(status='failed',error=str(error));raise
    finally:save()


if __name__=='__main__':main()
