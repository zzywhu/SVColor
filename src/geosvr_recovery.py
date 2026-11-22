"""Verify native complete-state checkpoint ancestry without loading GPU models."""
import json
from pathlib import Path


def training_lineage(run, record):
    """Count the used prefix at each level and verify its three exact files."""
    used_until = record['final_iteration']
    lineage, seen = [], set()
    while True:
        run = Path(run).resolve()
        if run in seen:
            raise ValueError('Cyclic checkpoint ancestry')
        seen.add(run)
        start = record['start_iteration']
        if not start <= used_until <= record['final_iteration'] or record['training_updates'] != record['final_iteration'] - start:
            raise ValueError('Invalid continuation iteration accounting')
        lineage.append(dict(run=str(run), start_iteration=start, used_until=used_until,
            used_updates=used_until-start, status=record['status'], recorded_wall_seconds=record.get('seconds'),
            recorded_wall_includes_unused_suffix=used_until < record['final_iteration']))
        if not start:
            return lineage
        if not record.get('restored_training_state') or not record.get('prefix_run'):
            raise ValueError('A model-only continuation is not a matched full-training prefix')
        parent = Path(record['prefix_run']).resolve()
        previous = json.loads((parent/'run.json').read_text())
        for key in ('pose_sha256', 'train_frames', 'heldout_frames', 'color_layout', 'schedule_steps', 'final_iteration'):
            if record[key] != previous[key]:
                raise ValueError(f'Continuation ancestry changed: {key}')
        if record.get('camera_pixels', 'legacy') != previous.get('camera_pixels', 'legacy'):
            raise ValueError('Continuation ancestry changed the camera model')
        if record['settings'].get('pose_update_policy','baseline') != previous['settings'].get('pose_update_policy','baseline'):
            raise ValueError('Continuation ancestry changed the camera update policy')
        if record['settings'].get('ba_sampling','baseline') != previous['settings'].get('ba_sampling','baseline'):
            raise ValueError('Continuation ancestry changed BA sampling')
        overrides = record.get('restore_overrides', {})
        if set(overrides)-{'map_lr_decay'} or any(record['settings'].get(key) != value for key,value in overrides.items()):
            raise ValueError('Unsupported or inconsistent ancestry policy override')
        for key,value in previous['settings'].items():
            if key not in overrides and record['settings'][key] != value:
                raise ValueError(f'Continuation ancestry changed factor: {key}')
        for suffix in ('model', 'optim', 'svcolor'):
            filename = f'iter{start:06d}_{suffix}.pt'
            source = parent/'geosvr/checkpoints'/filename
            loaded = run/'geosvr/checkpoints'/filename
            if not source.is_file() or not loaded.is_file() or not source.samefile(loaded):
                raise ValueError(f'Continuation does not link its exact source {suffix} checkpoint')
        used_until = start
        run, record = parent, previous
