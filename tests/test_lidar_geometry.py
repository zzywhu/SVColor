import numpy as np
import pytest
import torch

from src.lidar_geometry import EpochRaySampler, GeometryRayField, scan_plane_labels, depth_normal_patch_loss


def test_full_pool_sampling_visits_every_return_before_reuse():
    sampler = EpochRaySampler(17, device='cpu')
    values = torch.cat([sampler.sample(7) for _ in range(5)])
    assert values[:17].sort().values.tolist() == list(range(17))
    assert values[17:34].sort().values.tolist() == list(range(17))
    assert sampler.visits == 35


def test_scan_planes_require_confirmation_by_another_scan():
    x, y = np.meshgrid(np.linspace(-.5, .5, 35), np.linspace(-.5, .5, 35))
    points = np.column_stack((x.ravel(), y.ravel(), np.ones(x.size))).astype(np.float32)
    normal, valid, _ = scan_plane_labels(points, np.arange(len(points)) % 3)
    assert valid.mean() > .9
    np.testing.assert_allclose(np.abs(normal[valid, 2]), 1., atol=1e-5)
    _, valid, _ = scan_plane_labels(points, np.zeros(len(points), dtype=int))
    assert not valid.any()


def test_depth_normal_consistency_reaches_both_ranges_and_gradient_normals():
    directions = torch.nn.functional.normalize(torch.tensor([[[.1, 0., 1.], [-.1, 0., 1.],
                                                              [0., .1, 1.], [0., -.1, 1.]]]), dim=-1)
    depth = (2 / directions[..., 2]).requires_grad_()
    normal = torch.tensor([[.3, 0., 1.]], requires_grad=True)
    origin = torch.zeros(1, 3)
    loss, count = depth_normal_patch_loss(origin, directions, depth, normal, torch.tensor([True]))
    assert count == 1 and loss > 0
    loss.backward()
    assert depth.grad.abs().sum() > 0 and normal.grad.abs().sum() > 0
    assert torch.isfinite(depth.grad).all() and torch.isfinite(normal.grad).all()
    perfect, _ = depth_normal_patch_loss(origin, directions, depth.detach(), torch.tensor([[0., 0., 1.]]), torch.tensor([True]))
    torch.testing.assert_close(perfect, torch.tensor(0.))
    masked, count = depth_normal_patch_loss(origin, directions, depth, normal, torch.tensor([False]))
    assert count == 0 and masked == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_native_fixed_geometry_density_gradients():
    from types import SimpleNamespace
    from src.config import cfg
    from src.pure_geometry_worker import initialize
    from src.sparse_voxel_model import SparseVoxelModel
    origins = np.zeros((4,3), np.float32)
    directions = np.array([[0.,0.,1.],[1.,0.,0.],[-1.,0.,0.],[0.,1.,0.]], np.float32)
    ranges = np.full(4, 1.5, np.float32)
    rays = SimpleNamespace(origins=origins, directions=directions, ranges=ranges)
    model = SparseVoxelModel(cfg.model)
    model.n_samp_per_vox = 3
    initialize(model,rays,4,1024,bounds=(np.zeros(3),4.0))
    field = GeometryRayField(model)
    o,d,r = (torch.tensor(v,device="cuda") for v in (origins,directions,ranges))
    package = field.integrate(o,d,r,.1,surface=False)
    assert package['hit_supported'].all()
    package['nll'].mean().backward()
    gradient = model._geo_grid_pts.grad
    assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0
    assert model._sh0.grad is None and model._shs.grad is None
