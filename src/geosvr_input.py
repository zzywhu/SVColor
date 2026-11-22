"""Export native EasyColor images and camera poses to GeoSVR NeRF JSON."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
from src.dataloader.pose_inputs import camera_table
from src.dataloader.reader_easycolor import capture_metadata
from src.geosvr_camera import raster_intrinsics


def export(source, calibration, final_pose, output, *, camera_pixels='legacy'):
    meta = capture_metadata(source, calibration)
    poses = camera_table(final_pose, meta['frames'])
    width, height = meta['image_size']
    k = np.asarray(meta['intrinsics'])
    native_k = raster_intrinsics(k, camera_pixels)
    output.mkdir(parents=True, exist_ok=False)
    image_dir = output/'images'
    image_dir.mkdir()
    frames = []
    for frame, w2c in zip(meta['frames'], poses):
        original = Path(frame['image'])
        with Image.open(original) as im:
            if im.size != (width, height):
                raise ValueError(f'Unexpected native image size: {original}')
        (image_dir/original.name).symlink_to(original)
        c2w = np.linalg.inv(w2c)
        c2w[:3, 1:3] *= -1  # OpenCV to the official reader's OpenGL convention.
        frames.append(dict(file_path=f'images/{original.name}', transform_matrix=c2w.tolist()))
        restored = c2w.copy()
        restored[:3, 1:3] *= -1
        np.testing.assert_allclose(np.linalg.inv(restored), w2c, atol=1e-10, rtol=1e-10)
    document = dict(w=width, h=height, camera_angle_x=float(2*np.arctan(width/(2*k[0, 0]))),
                    camera_angle_y=float(2*np.arctan(height/(2*k[1, 1]))),
                    cx=float(native_k[0, 2]), cy=float(native_k[1, 2]), frames=frames)
    (output/'transforms.json').write_text(json.dumps(document, indent=2)+'\n')
    meta['frames'] = [dict(frame, w2c=p.tolist()) for frame,p in zip(meta['frames'], poses)]
    meta['camera_pose_source'] = str(final_pose.resolve())
    meta['geosvr_camera_pixels'] = camera_pixels
    meta['raster_intrinsics'] = native_k.tolist()
    (output/'easycolor_manifest.json').write_text(json.dumps(meta, indent=2)+'\n')
    return dict(images=len(frames), width=width, height=height, final_pose=str(final_pose.resolve()),
                pose_sha256=hashlib.sha256(final_pose.read_bytes()).hexdigest(),
                camera_poses='Fixed final poses, no BA', images_resized=False, camera_pixels=camera_pixels,
                lidar_training=False, input_format='Official NeRF transforms.json, native-image symlinks',
                bounding='Official camera_median heuristic; no LiDAR geometry or density checkpoint')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('/media/zzy/T7/SLAM_DATASET/EasyColor-Dataset/r3lio/Campus_obj'))
    parser.add_argument('--calibration', type=Path, default=ROOT/'cfg/easycolor_r3lio_calibration.yaml')
    parser.add_argument('--final-pose', type=Path, help='Default: pose/pose_final.txt in the raw sequence')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--camera-pixels', choices=('legacy','opencv'), default='legacy')
    args = parser.parse_args()
    args.final_pose = args.final_pose or args.source/'pose/pose_final.txt'
    out = args.output_dir or ROOT/'output/EasyColor'/args.source.name/datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')
    out.mkdir(parents=True, exist_ok=False)
    (out/'pose_fixed.txt').write_bytes(args.final_pose.read_bytes())
    report = export(args.source, args.calibration, args.final_pose, out/'input', camera_pixels=args.camera_pixels)
    report.update(algorithm='Official GeoSVR', repository='https://github.com/Fictionarry/GeoSVR',
                  commit='44bf7e74471e4cbeb2a11a7f86870208a2861bd1', status='prepared',
                  conda_environment='geosvr', pose_optimization=False,
                  official_config='cfg/mipnerf360_mesh.yaml', planned_iterations=20000,
                  train_frames=[i for i in range(report['images']) if i%8],
                  heldout_frames=[i for i in range(report['images']) if not i%8])
    (out/'run.json').write_text(json.dumps(report, indent=2)+'\n')
    print(out)


if __name__ == '__main__':
    main()
