"""Explicit conversion between OpenCV pixel indices and native CUDA ray centers."""
import numpy as np


def raster_intrinsics(intrinsics, pixels='legacy'):
    """Native rays use (index + .5 - principal) / focal, unlike OpenCV."""
    if pixels not in ('legacy', 'opencv'):
        raise ValueError(f'Unknown GeoSVR pixel convention: {pixels}')
    k = np.asarray(intrinsics, dtype=np.float64).copy()
    if pixels == 'opencv':
        k[:2, 2] += .5
    return k


def manifest_camera(meta, pose):
    from src.cameras import MiniCam
    w,h=meta['image_size']
    k=np.array(meta['raster_intrinsics'])
    return MiniCam(np.linalg.inv(pose).astype('f'),2*np.arctan(w/(2*k[0,0])),
                   2*np.arctan(h/(2*k[1,1])),w,h,cx_p=k[0,2]/w,cy_p=k[1,2]/h)
