
import numpy as np
import pytest

from src.geosvr_camera import raster_intrinsics


@pytest.mark.parametrize('k', [
    [[500.,0.,375.],[0.,500.,375.],[0.,0.,1.]],
    [[620.,0.,317.2],[0.,590.,238.1],[0.,0.,1.]],
])
def test_cuda_rays_roundtrip_to_original_opencv_indices(k):
    k=np.asarray(k);native=raster_intrinsics(k,'opencv')
    uv=np.array([[0.,0.],[100.,200.],[639.,479.],[301.25,127.5]])
    # Forward ray expression from native auxiliary.h and utils.cu.
    ray_xy=(uv+.5-native[:2,2])/np.diag(native)[:2]
    recovered=ray_xy*np.diag(k)[:2]+k[:2,2]
    np.testing.assert_allclose(recovered,uv,atol=1e-12)
