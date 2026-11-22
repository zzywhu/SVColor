from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.geometry_regularization import GeometryRegularizer, GeometrySettings, sample_map


def test_geometry_schedule_and_bilinear_depth_gradient():
    camera = SimpleNamespace(image_name='a', w2c=torch.eye(4))
    regularizer = GeometryRegularizer(GeometrySettings(mode='surface'), [camera])
    options = {}
    regularizer.configure_render(options, 4000)
    assert options['lambda_ascending'] == 0
    regularizer.configure_render(options, 5000)
    assert options['lambda_ascending'] == -5e-7
    assert options['output_depth'] and options['output_normal'] and options['output_T']
    depth = torch.arange(16.).reshape(1, 4, 4).requires_grad_()
    pixels = torch.tensor([[[1.2, 1.3]]], requires_grad=True)
    sample_map(depth, pixels).sum().backward()
    torch.testing.assert_close(pixels.grad, torch.tensor([[[1., 4.]]]))
    assert depth.grad.sum() == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_geosvr_rectification_cuda_injects_density_gradient():
    from src.cameras import Camera
    from src.sparse_voxel_model import SparseVoxelModel
    from src.utils.activation_utils import exp_linear_11_inverse
    from svraster_cuda.meta import STEP_SZ_SCALE

    model = SparseVoxelModel(n_samp_per_vox=3)
    model.ijkl_init(np.array([1., 1., 3.]), 4., torch.tensor([[0, 0, 0]], device='cuda'),
                    1, density=-5.)
    raw = exp_linear_11_inverse(torch.tensor([.3, 2.], device='cuda') / (2 * STEP_SZ_SCALE))
    with torch.no_grad():
        model._geo_grid_pts[model.vox_key[0].long(), 0] = raw.repeat(4)
    cam = Camera('test', np.eye(4), .1, .1, .5, .5, image=torch.zeros(3, 4, 4))
    model.render(cam, ss=1., lambda_ascending=-1e-5)['color'].sum().mul(0).backward()
    assert model._geo_grid_pts.grad.abs().sum() > 0, 'Rebuild the CUDA extension for GeoSVR'
    assert torch.isfinite(model._geo_grid_pts.grad).all()
    assert model._sh0.grad.abs().sum() == 0
    assert cam.w2c.grad is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_multiview_geometry_updates_source_depth_with_frozen_cameras():
    from src.cameras import Camera

    width = 48
    y, x = torch.meshgrid(torch.arange(width), torch.arange(width), indexing='ij')
    pattern = (.5 + .23 * torch.sin(x / 2.) + .2 * torch.cos(y / 3.)).clamp(0, 1)
    image = pattern.expand(3, -1, -1)
    first = Camera('a', np.eye(4), 1., 1., .5, .5, image=image)
    pose = np.eye(4)
    pose[0, 3] = -.1
    other = Camera('b', pose, 1., 1., .5, .5, image=image)
    depth = torch.full((width, width), 2., device='cuda', requires_grad=True)
    normal = torch.zeros(3, width, width, device='cuda')
    normal[2] = 1
    alpha = torch.zeros(1, width, width, device='cuda')
    model = SimpleNamespace(render=lambda *a, **kw: dict(depth=torch.stack((depth.detach(), depth.detach())),
                                                        T=alpha))
    settings = GeometrySettings(mode='multiview', patches=64)
    regularizer = GeometryRegularizer(settings, [first, other])
    loss = regularizer.multiview(model, first, depth, normal, torch.ones_like(depth, dtype=torch.bool), 6000)
    assert torch.isfinite(loss) and loss > 0
    loss.backward()
    assert depth.grad.abs().sum() > 0
    assert first.w2c.grad is None and other.w2c.grad is None
