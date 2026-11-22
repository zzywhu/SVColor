import numpy as np
import pytest
import torch

from src.lidar_geometry import EpochRaySampler, GeometryRayField, scan_plane_labels, geometry_loss, depth_normal_patch_loss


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


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_support_pruning_keeps_observed_cells_and_removes_far_cells():
    from scripts.validate_lidar_geometry import prune_unsupported
    from src.sparse_voxel_model import SparseVoxelModel

    model = SparseVoxelModel(n_samp_per_vox=3)
    model.ijkl_init(np.ones(3), 2., torch.tensor([[0, 0, 0], [3, 3, 3]], device='cuda'), 2, density=-3.)
    result = prune_unsupported(model, np.array([[.25, .25, .25]], np.float32))
    assert result['removed'] == 1 and model.num_voxels == 1
    torch.testing.assert_close(model.vox_center, torch.tensor([[.25, .25, .25]], device='cuda'))
    torch.testing.assert_close(model._geo_grid_pts, torch.full_like(model._geo_grid_pts, -3.))


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_support_margin_controls_pruning_without_removing_the_hit_cell():
    from scripts.validate_lidar_geometry import prune_unsupported
    from src.sparse_voxel_model import SparseVoxelModel

    point = np.array([[.25, .25, .71]], np.float32)
    for margin, expected in ((.05, 2), (.02, 1), (0., 1)):
        model = SparseVoxelModel(n_samp_per_vox=3)
        model.ijkl_init(np.ones(3), 2., torch.tensor([[0, 0, 0], [0, 0, 1]], device='cuda'), 2, density=-3.)
        prune_unsupported(model, point, margin)
        assert model.num_voxels == expected
        field = GeometryRayField(model)
        assert field.lookup(torch.from_numpy(point).cuda()).item() >= 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_live_geometry_matches_return_integrals_and_updates_only_density():
    from src.dataloader.lidar_rays import LidarRays
    from src.lidar_field import LidarRayField
    from src.sparse_voxel_model import SparseVoxelModel

    model = SparseVoxelModel(n_samp_per_vox=3)
    model.ijkl_init(np.ones(3), 2., torch.tensor([[0, 0, 0]], device='cuda'), 1, density=-3.)
    model._sh0.requires_grad_(False)
    model._shs.requires_grad_(False)
    rays = LidarRays(np.array([[.5, .5, -1]], np.float32), np.array([[0., 0., 1]], np.float32),
                     np.array([1.5], np.float32), (), 0.)
    origin, direction, ranges = [torch.from_numpy(v).cuda() for v in (rays.origins, rays.directions, rays.ranges)]
    field = GeometryRayField(model)
    actual = field.integrate(origin, direction, ranges, .1)
    expected = LidarRayField(model, rays, .1).loss(torch.tensor([0], device='cuda'))
    torch.testing.assert_close(actual['nll'].mean(), expected, atol=2e-5, rtol=2e-5)
    loss, _ = geometry_loss(actual, ranges, direction, torch.tensor([True], device='cuda'), .1, .1)
    loss.backward()
    assert model._geo_grid_pts.grad.abs().sum() > 0
    assert torch.isfinite(model._geo_grid_pts.grad).all()
    assert model._sh0.grad is None and model._shs.grad is None
    old = actual['mass'].detach().clone()
    with torch.no_grad():
        model._geo_grid_pts.add_(1)
    assert field.integrate(origin, direction, ranges, .1)['mass'] > old
    points = torch.tensor([[.2, .2, .2], [1.2, 1.2, 1.2]], device='cuda')
    assert field.lookup(points).tolist() == [0, -1]
