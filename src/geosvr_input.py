"""Export native EasyColor images and camera poses to GeoSVR NeRF JSON."""
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

from src.dataloader.pose_inputs import camera_table
from src.dataloader.reader_easycolor import capture_metadata, manifest_image
from src.geosvr_camera import raster_intrinsics


def export(source, calibration, final_pose, output, *, camera_pixels='legacy', all_lidar_scans=False, image_dir=None):
    meta = capture_metadata(source, calibration, camera_pose_path=final_pose, all_lidar_scans=all_lidar_scans,
                            image_dir=image_dir)
    if image_dir is not None:
        meta['source_image_dir'] = str(Path(image_dir).resolve())
    poses = camera_table(final_pose, meta['frames'])
    width, height = meta['image_size']
    k = np.asarray(meta['intrinsics'])
    native_k = raster_intrinsics(k, camera_pixels)
    output.mkdir(parents=True, exist_ok=False)
    image_dir = output/'images'
    image_dir.mkdir()
    frames = []
    for index,(frame, w2c) in enumerate(zip(meta['frames'], poses)):
        original = Path(frame['image'])
        with Image.open(original) as im:
            if im.size != (width, height):
                raise ValueError(f'Unexpected native image size: {original}')
        target = image_dir/original.name
        if frame.get('rectify'):
            target = target.with_suffix('.png')
            if not cv2.imwrite(str(target),manifest_image(meta,index)):
                raise OSError(f'Cannot write rectified image: {target}')
            frame.update(image=str(target.resolve()),rectify=False)
        else:
            target.symlink_to(original)
        c2w = np.linalg.inv(w2c)
        c2w[:3, 1:3] *= -1  # OpenCV to the official reader's OpenGL convention.
        frames.append(dict(file_path=f'images/{target.name}', transform_matrix=c2w.tolist()))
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
                lidar_training=False, input_format='Official NeRF transforms.json, native-size pinhole images',
                bounding='Official camera_median heuristic; no LiDAR geometry or density checkpoint')
