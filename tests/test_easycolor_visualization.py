import hashlib
import json
from pathlib import Path

from src.easycolor_visualization import SOURCE, cache_directory, native_command


def test_original_easycolor_renderer_and_documented_startup_patch():
    provenance=json.loads((SOURCE/'UPSTREAM.json').read_text())
    assert 'EasyColor PoseVisualizer' in provenance['component']
    copied={entry['local']:entry for entry in provenance['files']}
    assert 'src/pose_visualizer.cpp' in copied and 'include/pose_visualizer.h' in copied
    for name,entry in copied.items():
        assert hashlib.sha256((SOURCE/name).read_bytes()).hexdigest()==entry['sha256'],name
        if 'upstream_sha256' in entry:
            original=(SOURCE/name).read_text().replace(
                'PointCloudMode pointCloudMode = PointCloudMode::Crossfade;',
                'PointCloudMode pointCloudMode = PointCloudMode::After;')
            assert hashlib.sha256(original.encode()).hexdigest()==entry['upstream_sha256']


def test_native_launcher_uses_initial_and_final_files_without_a_fake_pnp_stage(tmp_path):
    command=native_command('/viewer',tmp_path,validate_only=True)
    assert command==['/viewer','--cloud-init',str(tmp_path/'initial.pcd'),
                     '--cloud-final',str(tmp_path/'optimized.pcd'),
                     '--pose-init',str(tmp_path/'pose_init.txt'),
                     '--pose-final',str(tmp_path/'pose_final.txt'),'--validate-only']


def test_native_cloud_cache_changes_when_camera_pose_changes(tmp_path):
    run=tmp_path/'run';run.mkdir()
    (run/'run.json').write_text(json.dumps(dict(train_frames=[1,2,3])))
    for name in ('input_manifest.json','pose_init.txt','pose_final.txt'):
        (run/name).write_text(name)
    a=cache_directory(run,tmp_path/'cache')
    assert cache_directory(run,tmp_path/'cache')==a
    (run/'pose_final.txt').write_text('updated pose')
    assert cache_directory(run,tmp_path/'cache')!=a
