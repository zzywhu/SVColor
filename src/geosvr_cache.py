"""Pose-independent monocular prior cache, owned outside experiment outputs."""
import hashlib
import json
import os
from pathlib import Path
import shutil


def image_identity(meta):
    """Invalidate priors when native RGB content or resolution changes."""
    images = []
    for frame in meta['frames']:
        path = Path(frame['image'])
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024*1024), b''):
                digest.update(block)
        images.append(dict(name=path.stem, sha256=digest.hexdigest()))
    return dict(version=1, model='depth-anything/Depth-Anything-V2-Large-hf',
                image_size=meta['image_size'], images=images)


def cache_directory(meta, root):
    identity = image_identity(meta)
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    directory = Path(root).resolve()/'mono_priors'/key
    manifest = directory/'identity.json'
    directory.mkdir(parents=True, exist_ok=True)
    if manifest.exists():
        if json.loads(manifest.read_text()) != identity:
            raise ValueError(f'Monocular cache identity mismatch: {directory}')
    else:
        # Exclusive create also guards against simultaneous incompatible setup.
        with manifest.open('x') as stream:
            json.dump(identity, stream, indent=2)
            stream.write('\n')
    return directory


def attach_mono_cache(meta, root, prepared):
    directory = cache_directory(meta, root)
    (Path(prepared)/'mono_priors').symlink_to(directory, target_is_directory=True)
    return dict(path=str(directory), identity_sha256=directory.name,
                depends_on='Native RGB bytes, frame names, image size and prior model; no poses')


def migrate_mono_cache(run, root):
    """Copy/link completed RGB priors once; the cache has no links into old output."""
    run = Path(run).resolve()
    manifest = run/'input_manifest.json'
    if not manifest.exists():
        manifest = run/'input/easycolor_manifest.json'
    meta = json.loads(manifest.read_text())
    directory = cache_directory(meta, root)
    source = run/'input/mono_priors/depthanythingv2'
    destination = directory/'depthanythingv2'
    destination.mkdir(exist_ok=True)
    record = json.loads((run/'run.json').read_text()) if (run/'run.json').exists() else {}
    train_ids = set(record.get('train_frames', [i for i in range(len(meta['frames'])) if i % 8]))
    copied = 0
    for index, frame in enumerate(meta['frames']):
        name = Path(frame['image']).stem
        pair = [source/(name+suffix) for suffix in ('.png', '.npy')]
        # Native GeoSVR may infer training-camera priors only. Held-out priors
        # are optional; a missing member of an existing pair is still an error.
        if index not in train_ids and not any(path.exists() for path in pair):
            continue
        for suffix in ('.png', '.npy'):
            original, target = source/(name+suffix), destination/(name+suffix)
            if not original.is_file() or not original.stat().st_size:
                raise ValueError(f'Missing or empty prior: {original}')
            if target.exists():
                if target.read_bytes() != original.read_bytes():
                    raise ValueError(f'Existing cache content differs: {target}')
                continue
            try:
                os.link(original.resolve(), target)
            except OSError:
                shutil.copy2(original, target)
            copied += 1
    report = dict(source_run=str(run), copied_files=copied, cache=str(directory),
                  independent_of_source_directory=True)
    (directory/'migration.json').write_text(json.dumps(report, indent=2)+'\n')
    return report
