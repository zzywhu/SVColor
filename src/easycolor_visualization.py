"""Launch the original EasyColor native PoseVisualizer on SVColor results."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'src/easycolor_viewer'
DEFAULT_CACHE = ROOT/'.cache/easycolor_viewer'


def build_viewer(build_dir, jobs=4):
    """Compile the vendored original renderer with the ROS-free input adapter."""
    build_dir = Path(build_dir).resolve()
    binary = build_dir/'svcolor_easycolor_viewer'
    digest = hashlib.sha256()
    for path in sorted(p for p in SOURCE.rglob('*') if p.is_file()):
        digest.update(str(path.relative_to(SOURCE)).encode())
        digest.update(path.read_bytes())
    stamp = build_dir/'source.sha256'
    identity = digest.hexdigest()
    if binary.is_file() and stamp.is_file() and stamp.read_text().strip()==identity:
        return binary
    build_dir.mkdir(parents=True,exist_ok=True)
    subprocess.run(['cmake','-S',str(SOURCE),'-B',str(build_dir),'-DCMAKE_BUILD_TYPE=Release',
                    '-DCMAKE_PREFIX_PATH=/usr/local;/usr'],check=True)
    subprocess.run(['cmake','--build',str(build_dir),'--parallel',str(jobs)],check=True)
    stamp.write_text(identity+'\n')
    return binary


def cache_directory(run, cache_root):
    """Input-only cache key; UI changes do not require coloring clouds again."""
    run = Path(run).resolve()
    record = json.loads((run/'run.json').read_text())
    digest = hashlib.sha256(str(run).encode())
    digest.update(json.dumps(record['train_frames']).encode())
    for path in (run/'input_manifest.json',run/'pose_init.txt',run/'pose_final.txt',ROOT/'src/colored_cloud.py'):
        digest.update(path.read_bytes())
    return Path(cache_root).resolve()/f'{run.parent.name}_{digest.hexdigest()[:20]}'


def prepare_inputs(run, cache_root, *, rebuild=False):
    from src.colored_cloud import build_clouds
    from src.dataloader.pose_inputs import camera_table, write_camera_table

    run = Path(run).resolve()
    record = json.loads((run/'run.json').read_text())
    if record.get('backend')!='geosvr' or record['status']!='complete':
        raise ValueError('Expected a completed GeoSVR SVColor run with final poses')
    directory = cache_directory(run,cache_root)
    expected = ['initial.pcd','optimized.pcd','pose_init.txt','pose_final.txt','manifest.json']
    if not rebuild and all((directory/name).is_file() for name in expected):
        return directory
    if directory.exists() and any(directory.iterdir()):
        if not rebuild:
            raise ValueError(f'Incomplete viewer cache: {directory}; use --rebuild')
    meta = json.loads((run/'input_manifest.json').read_text())
    poses = dict(initial=camera_table(run/'pose_init.txt',meta['frames']),
                 optimized=camera_table(run/'pose_final.txt',meta['frames']))
    Path(cache_root).mkdir(parents=True,exist_ok=True)
    print('Preparing independently colored full-resolution LiDAR clouds; subsequent launches reuse this cache.',flush=True)
    with TemporaryDirectory(prefix='.preparing_',dir=cache_root) as work:
        work = Path(work)
        counts = build_clouds(work,meta,poses,record['train_frames'])
        if any(count<=0 for count in counts.values()):
            raise ValueError('No visible colored points for at least one pose set')
        for name,table in poses.items():
            filename='pose_init.txt' if name=='initial' else 'pose_final.txt'
            write_camera_table(work/filename,[dict(frame,w2c=pose) for frame,pose in zip(meta['frames'],table)])
        manifest=dict(source_run=str(run),camera_count=len(meta['frames']),point_counts=counts,
            train_frames=record['train_frames'],coloring='Independent training-photo coloring per camera pose set',
            lidar_trajectory='Fixed input trajectory',pose_convention='idx timestamp Rcw(row-major9) tcw3',
            geometry='Unmodified raw-LiDAR coloring pipeline; no rendering/optimizer/localization updates')
        (work/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        directory.mkdir(parents=True,exist_ok=True)
        for name in expected:
            os.replace(work/name,directory/name)
    return directory


def native_command(binary, inputs, *, validate_only=False):
    inputs = Path(inputs)
    command=[str(binary),'--cloud-init',str(inputs/'initial.pcd'),
             '--cloud-final',str(inputs/'optimized.pcd'),'--pose-init',str(inputs/'pose_init.txt'),
             '--pose-final',str(inputs/'pose_final.txt')]
    if validate_only:
        command.append('--validate-only')
    return command


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,help='Completed SVColor run')
    parser.add_argument('--cache-root',type=Path,default=DEFAULT_CACHE/'inputs')
    parser.add_argument('--build-dir',type=Path,default=DEFAULT_CACHE/'build')
    parser.add_argument('--jobs',type=int,default=4)
    parser.add_argument('--build-only',action='store_true',help='Compile without loading data or opening a window')
    parser.add_argument('--prepare-only',action='store_true',help='Prepare native viewer inputs without opening a window')
    parser.add_argument('--validate-only',action='store_true',help='Load clouds/poses in the native adapter without opening a window')
    parser.add_argument('--rebuild',action='store_true',help='Recolor cached clouds from source training photos')
    args=parser.parse_args(argv)
    if args.jobs<=0 or (not args.build_only and args.run is None):
        parser.error('Positive --jobs and --run are required (except with --build-only)')
    if not shutil.which('cmake'):
        parser.error('CMake is required to build the native EasyColor viewer')
    binary=build_viewer(args.build_dir,args.jobs)
    print('Native EasyColor viewer:',binary,flush=True)
    if args.build_only:
        return
    inputs=prepare_inputs(args.run,args.cache_root,rebuild=args.rebuild)
    print('Viewer inputs:',inputs,flush=True)
    if args.prepare_only:
        return
    subprocess.run(native_command(binary,inputs,validate_only=args.validate_only),check=True)
