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


def pose_intrinsics(meta):
    """Index-space intrinsics for analytic BA, matching the exported raster rays."""
    expected = raster_intrinsics(meta['intrinsics'], meta.get('geosvr_camera_pixels', 'legacy'))
    if 'raster_intrinsics' in meta:
        np.testing.assert_allclose(meta['raster_intrinsics'], expected, atol=1e-10, rtol=0)
    expected[:2, 2] -= .5
    return expected


def configure_geometry_camera(camera, meta):
    """Align native PGSR integer-grid depth geometry with the CUDA raster rays.

    Old experiments remain untouched. The OpenCV adapter also handles off-center
    principal points, which upstream's uppercase Cx/Cy otherwise ignore.
    """
    if meta.get('geosvr_camera_pixels', 'legacy') != 'opencv':
        return
    k = pose_intrinsics(meta)
    width, height = meta['image_size']
    sx, sy = camera.image_width / width, camera.image_height / height
    # Pixel-center-preserving scaling: x' = (x + .5) * scale - .5.
    # Native get_k/get_inv_k build tensors from these scalars. NumPy float64
    # values would silently make double matrices and break PGSR float32 matmul.
    camera.Fx, camera.Fy = float(k[0, 0] * sx), float(k[1, 1] * sy)
    camera.Cx, camera.Cy = float((k[0, 2] + .5) * sx - .5), float((k[1, 2] + .5) * sy - .5)
    np.testing.assert_allclose([camera.cx - .5, camera.cy - .5],
                               [camera.Cx, camera.Cy], atol=1e-6, rtol=0)
