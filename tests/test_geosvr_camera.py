from types import SimpleNamespace

import numpy as np
import pytest

from src.geosvr_camera import configure_geometry_camera, pose_intrinsics, raster_intrinsics


@pytest.mark.parametrize('k', [
    [[500.,0.,375.],[0.,500.,375.],[0.,0.,1.]],
    [[620.,0.,317.2],[0.,590.,238.1],[0.,0.,1.]],
])
def test_cuda_rays_roundtrip_to_original_opencv_indices(k):
    k=np.asarray(k);native=raster_intrinsics(k,'opencv')
    meta=dict(intrinsics=k.tolist(),raster_intrinsics=native.tolist(),geosvr_camera_pixels='opencv')
    uv=np.array([[0.,0.],[100.,200.],[639.,479.],[301.25,127.5]])
    # Forward ray expression from native auxiliary.h and utils.cu.
    ray_xy=(uv+.5-native[:2,2])/np.diag(native)[:2]
    recovered=ray_xy*np.diag(k)[:2]+k[:2,2]
    np.testing.assert_allclose(recovered,uv,atol=1e-12)
    np.testing.assert_allclose(pose_intrinsics(meta),k,atol=1e-12)
    # Legacy controls keep their previous half-pixel difference exactly.
    old=pose_intrinsics(dict(intrinsics=k.tolist()))
    np.testing.assert_allclose(old[:2,2],k[:2,2]-.5)


def test_geometry_camera_uses_same_off_center_scaled_rays():
    k=np.array([[620.,0.,317.2],[0.,590.,238.1],[0.,0.,1.]])
    native=raster_intrinsics(k,'opencv')
    meta=dict(intrinsics=k.tolist(),raster_intrinsics=native.tolist(),
              geosvr_camera_pixels='opencv',image_size=[640,480])
    cam=SimpleNamespace(image_width=320,image_height=240,cx=native[0,2]/2,cy=native[1,2]/2)
    configure_geometry_camera(cam,meta)
    assert all(type(value) is float for value in (cam.Fx,cam.Fy,cam.Cx,cam.Cy))
    uv=np.array([73.,96.])
    native_ray=(uv+.5-np.array([cam.cx,cam.cy]))/np.array([cam.Fx,cam.Fy])
    geometry_ray=(uv-np.array([cam.Cx,cam.Cy]))/np.array([cam.Fx,cam.Fy])
    np.testing.assert_allclose(native_ray,geometry_ray,atol=1e-12)


def test_inconsistent_camera_manifest_is_rejected():
    k=np.array([[500.,0.,375.],[0.,500.,375.],[0.,0.,1.]])
    with pytest.raises(AssertionError):
        pose_intrinsics(dict(intrinsics=k.tolist(),raster_intrinsics=k.tolist(),geosvr_camera_pixels='opencv'))
