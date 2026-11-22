import numpy as np
from scipy.spatial.transform import Rotation
import torch

from src.pose_solver import solve_pose_system
from src.dataloader.pose_inputs import interpolate_heldout_poses


def test_pair_factor_moves_both_cameras_without_landmarks():
    class TranslationDifference:
        def evaluate(self, poses, jacobian):
            error = np.array([(poses[1, 0, 3] - poses[0, 0, 3] - 0.08) / 0.01])
            jac = np.zeros((1, 12))
            jac[0, [3, 9]] = [-100, 100]
            return error, jac if jacobian else None, np.arange(12)[None, :]

    initial = np.tile(np.eye(4), (2, 1, 1))
    result, history = solve_pose_system(
        initial, initial, TranslationDifference(), None, steps=4
    )
    np.testing.assert_allclose(result[:, 0, 3], [-0.04, 0.04], atol=0.001)
    assert history[0]["accepted"]

    heldout, _ = solve_pose_system(
        initial, initial, TranslationDifference(), None, steps=4, movable_cameras=[1],
    )
    np.testing.assert_array_equal(heldout[0], initial[0])
    np.testing.assert_allclose(heldout[1, 0, 3], .08, atol=.001)


def test_heldout_pose_queries_use_only_training_corrections():
    times = np.array([0.0, 1.0, 1.5, 3.0, 4.0])
    train, test = np.array([1, 3]), np.array([0, 2, 4])
    initial_c2w = np.tile(np.eye(4), (len(times), 1, 1))
    initial_c2w[:, 0, 3] = times
    initial_c2w[:, :3, :3] = Rotation.from_euler('y', times * 7, degrees=True).as_matrix()
    initial = np.linalg.inv(initial_c2w)
    corrected = initial_c2w[train].copy()
    corrected[:, :3, :3] = Rotation.from_euler('z', [10, 30], degrees=True).as_matrix() @ corrected[:, :3, :3]
    corrected[:, 1, 3] = [.1, .3]
    refined = np.full_like(initial, np.nan)
    refined[train] = np.linalg.inv(corrected)

    actual = np.linalg.inv(interpolate_heldout_poses(initial, refined, times, train, test))
    expected_rotations = Rotation.from_euler('z', [10, 15, 30], degrees=True).as_matrix()
    np.testing.assert_allclose(actual[:, :3, :3], expected_rotations @ initial_c2w[test, :3, :3], atol=1e-12)
    np.testing.assert_allclose(actual[:, :3, 3], [[0, .1, 0], [1.5, .15, 0], [4, .3, 0]], atol=1e-12)


def test_sh_view_direction_grad_and_pose_chain():
    from types import SimpleNamespace
    from src.pose_solver import left_increment
    from src.sh_pose_photo import pose_ray_jacobian, voxel_rgb

    dtype = torch.float64
    sh0 = torch.zeros((1, 3), dtype=dtype)
    shs = torch.zeros((1, 3, 3), dtype=dtype, requires_grad=True)
    with torch.no_grad():
        shs[0, :, 0] = torch.tensor([.03, .06, .14], dtype=dtype)
    model = SimpleNamespace(sh0=sh0, shs=shs, active_sh_degree=1,
                            vox_center=torch.tensor([[1., .3, 3.]], dtype=dtype))
    field = SimpleNamespace(model=model)
    index = torch.zeros(1, dtype=torch.long)
    local = torch.tensor([[.2, -.1, 1.]], dtype=dtype)
    p = np.eye(4)
    p[:3, :3] = Rotation.from_euler('xyz', [.1, -.3, .2]).as_matrix()
    p[:3, 3] = [.13, -.21, .5]

    def rays(pose):
        c2w = torch.as_tensor(np.linalg.inv(pose), dtype=dtype)
        return c2w[:3, 3][None], local @ c2w[:3, :3].T

    def residual(o, d):
        return voxel_rgb(field, o, index, index)[0, 0] + .2 * d[0, 0]

    origin, direction = [x.requires_grad_() for x in rays(p)]
    go, gd = torch.autograd.grad(residual(origin, direction), (origin, direction))
    assert go.abs().sum() > 0
    analytic = pose_ray_jacobian(torch.as_tensor(p[None, :3, :3]), direction, go, gd)
    eps = 1e-5
    finite = [(residual(*rays(left_increment(p, delta * eps))) -
               residual(*rays(left_increment(p, -delta * eps)))) / (2 * eps) for delta in np.eye(6)]
    torch.testing.assert_close(analytic[0], torch.stack(finite), atol=1e-8, rtol=1e-6)
    assert shs.grad is None


def test_sh_ray_factor_preserves_per_camera_background_and_ray_gradient():
    from types import SimpleNamespace
    from src.sh_pose_photo import render_sampled_rays

    # A ray with no voxel hits must keep its own background, including in a mixed batch.
    origin = torch.zeros(2, 3, requires_grad=True)
    direction = torch.tensor([[0., 0., 1.], [0., 0., 1.]], requires_grad=True)
    background = torch.tensor([[.1, .2, .3], [.7, .6, .5]])
    empty = torch.empty(0, dtype=torch.long)
    rgb, opacity = render_sampled_rays(None, origin, direction, (None, empty, empty), background)
    torch.testing.assert_close(rgb, background)
    assert not opacity.any()
    rgb.sum().backward()
    torch.testing.assert_close(origin.grad, torch.zeros_like(origin))
    torch.testing.assert_close(direction.grad, torch.zeros_like(direction))

    field = SimpleNamespace(model=SimpleNamespace(sh0=torch.zeros(1, 3),active_sh_degree=0))
    field.quadrature = lambda o,d,i: (None,torch.tensor([[.6]]),torch.tensor([.4,1.]))
    rgb, opacity = render_sampled_rays(field, origin, direction,
        (None,torch.tensor([0]),torch.tensor([0])),background)
    torch.testing.assert_close(rgb,torch.stack((.6*torch.ones(3)*.5+.4*background[0],background[1])))
    torch.testing.assert_close(opacity,torch.tensor([.6,0.]))


def test_lidar_keyframe_registration_keeps_first_scan_anchor(monkeypatch):
    from src.dataloader.lidar_rays import LidarRays
    import src.lidar_pose_ba as lidar

    ids = np.repeat(np.arange(3), 16)
    o = np.zeros((len(ids), 3), np.float32)
    d = o.copy()
    d[:, 0] = 1.
    rng = np.full(len(ids), 2., np.float32)
    measured = LidarRays(o, d, rng, ('a', 'b', 'c'), 0., np.arange(3.), ids)
    monkeypatch.setattr(lidar, 'ray_surfaces', lambda field, o, d: (rng + .07, d, np.ones(len(d), bool)))
    keys = lidar.LidarKeyframes(measured, stride=1)
    result = keys.update(None)
    assert result['accepted'] and result['cost_after'] < result['cost_before']
    np.testing.assert_array_equal(keys.corrections[0], np.zeros(6))
    estimated = keys.correct_rays(measured)
    assert np.all(estimated.origins[ids > 0, 0] > 0)
    np.testing.assert_array_equal(estimated.ranges, measured.ranges)
