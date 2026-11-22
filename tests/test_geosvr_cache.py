import json
from pathlib import Path
import shutil

from src.geosvr_cache import attach_mono_cache, cache_directory, migrate_mono_cache


def test_priors_survive_removing_source_run_and_invalidate_for_changed_rgb(tmp_path):
    image = tmp_path/'native.png'
    image.write_bytes(b'original native RGB')
    meta = dict(image_size=[750,750], frames=[dict(image=str(image), w2c=['irrelevant'])])
    old = tmp_path/'old'
    priors = old/'input/mono_priors/depthanythingv2'
    priors.mkdir(parents=True)
    (old/'input_manifest.json').write_text(json.dumps(meta))
    for suffix in ('.png', '.npy'):
        (priors/('native'+suffix)).write_bytes(b'completed prior'+suffix.encode())
    cache_root = tmp_path/'cache'
    report = migrate_mono_cache(old, cache_root)
    shutil.rmtree(old)
    cached = Path(report['cache'])
    assert not (cached/'depthanythingv2/native.png').is_symlink()
    assert (cached/'depthanythingv2/native.png').read_bytes() == b'completed prior.png'
    prepared = tmp_path/'prepared'
    prepared.mkdir()
    assert attach_mono_cache(meta, cache_root, prepared)['path'] == str(cached)
    meta['frames'][0]['w2c'] = ['different poses']
    assert cache_directory(meta, cache_root) == cached
    image.write_bytes(b'changed native RGB')
    assert cache_directory(meta, cache_root) != cached
