import numpy as np
import torch

from src.dataloader.lidar_rays import LidarRays
from src.lidar_octree import trace_intervals
from src.lidar_ray_loss import first_return_nll, segment_optical_depth
from src.utils.activation_utils import exp_linear_11
from svraster_cuda.meta import STEP_SZ_SCALE


def test_ray_traces_coarse_and_fine_leaves_and_splits_the_return_band():
    rays = LidarRays(
        np.array([[-1, .25, .25], [3, .25, .25], [-1, 3., .25]], dtype=np.float32),
        np.array([[1, 0, 0], [-1, 0, 0], [1, 0, 0]], dtype=np.float32),
        np.array([2.4, 2.4, 2.4], dtype=np.float32), (), 0.,
    )
    # [0,1)^3 plus the finer [1,1.5) x [0,.5)^2 leaf.
    segments = trace_intervals(rays, [0, 32], [1, 2], 2, np.zeros(3), 2., 0.2)
    np.testing.assert_array_equal(segments.offsets, [0, 3, 6, 6])
    np.testing.assert_array_equal(segments.leaves, [0, 1, 1, 1, 0, 0])
    np.testing.assert_allclose(segments.start, [1, 2, 2.2, 1.5, 2, 2.2])
    np.testing.assert_allclose(segments.stop, [2, 2.2, 2.5, 2, 2.2, 2.6])
    np.testing.assert_array_equal(segments.in_band, [False, False, True, False, False, True])


def test_first_return_gradients_clear_prefix_and_fill_band():
    d = torch.full((2, 8), -0.7, requires_grad=True)
    lengths = torch.tensor([0.15, 0.07])
    tau = segment_optical_depth(d, torch.zeros((2, 3)), torch.ones((2, 3)), lengths)
    torch.testing.assert_close(tau, lengths * STEP_SZ_SCALE * exp_linear_11(torch.tensor(-0.7)))
    first_return_nll(tau[0], tau[1]).backward()
    assert (d.grad[0] > 0).all()
    assert (d.grad[1] < 0).all()


def test_per_ray_return_bands_match_independent_traces():
    rays = LidarRays(np.array([[-1, .25, .25], [-1, .25, .25]], np.float32),
                     np.array([[1, 0, 0], [1, 0, 0]], np.float32),
                     np.array([1.5, 1.5], np.float32), (), 0.)
    widths = np.array([.05, .15])
    together = trace_intervals(rays, [0], [1], 1, np.zeros(3), 2., widths)
    for i, width in enumerate(widths):
        single = LidarRays(rays.origins[i:i+1], rays.directions[i:i+1], rays.ranges[i:i+1], (), 0.)
        expected = trace_intervals(single, [0], [1], 1, np.zeros(3), 2., width)
        span = slice(together.offsets[i], together.offsets[i+1])
        for name in ('leaves', 'start', 'stop', 'in_band'):
            np.testing.assert_array_equal(getattr(together, name)[span], getattr(expected, name))


def test_lidar_normal_loss_updates_density_direction():
    from types import SimpleNamespace
    from src.lidar_field import LidarRayField

    field = LidarRayField.__new__(LidarRayField)
    corners = torch.tensor([[x + .5*z] for x in (0., 1.) for y in (0., 1.) for z in (0., 1.)], requires_grad=True)
    field.model = SimpleNamespace(_geo_grid_pts=corners)
    field.vox_key = torch.arange(8)[None]
    field.hit_leaves = torch.tensor([0])
    field.hits = torch.tensor([[.5, .5, .5]])
    field.minima, field.sizes = torch.zeros(1, 3), torch.ones(1, 1)
    target, valid, ids = torch.tensor([[0., 0., 1.]]), torch.tensor([True]), torch.tensor([0])
    loss = field.normal_loss(ids, target, valid)
    loss.backward()
    assert torch.isfinite(corners.grad).all() and corners.grad.abs().sum() > 0
    with torch.no_grad():
        corners -= .1 * corners.grad
    assert field.normal_loss(ids, target, valid) < loss.detach()
