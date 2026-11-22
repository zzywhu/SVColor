"""GPU checks for continuous radiance, geometry gradients and split inheritance."""
import numpy as np
import pytest
import torch

from src.corner_scene import CornerIntegration
from src.lidar_ray_loss import segment_optical_depth
from src.utils.activation_utils import exp_linear_11
from svraster_cuda.meta import STEP_SZ_SCALE


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_ray_traversal_accepts_column_major_lidar_origins():
    from src.corner_ray_pose import SH0RayField
    from src.corner_scene import ray_intervals
    from src.sparse_voxel_model import SparseVoxelModel

    model = SparseVoxelModel(n_samp_per_vox=3)
    model.ijkl_init(np.zeros(3), 2., torch.tensor([[0, 0, 0]], device="cuda"), 1, density=.25)
    field = SH0RayField(model)
    origins = np.asfortranarray([[-.5, -.5, -2.], [.5, .5, -2.]])
    directions = np.asfortranarray([[0., 0., 1.], [0., 0., 1.]])
    actual = ray_intervals(field, origins, directions)
    expected = ray_intervals(field, np.ascontiguousarray(origins), np.ascontiguousarray(directions))
    assert expected[0].tolist() == [0, 1, 1]
    for a, e in zip(actual, expected):
        torch.testing.assert_close(a, e)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("degree", [0, 3, 8, 15])
def test_fused_integrator_matches_autograd(degree):
    device = "cuda"
    torch.manual_seed(3)
    density = torch.tensor(
        [0.1, 0.3, 0.4, 0.2, 0.5, 0.1, 0.3, 0.2], device=device, requires_grad=True
    )
    color = (torch.rand((8, 3), device=device) * 0.2).requires_grad_()
    high = (torch.rand((1, 15, 3), device=device) * 0.01).requires_grad_()
    background = torch.full((1, 3), 0.4, device=device, requires_grad=True)
    basis = torch.ones((1, 15), device=device) * 0.1
    origin = torch.tensor([[-0.2, 0.3, 0.4]], device=device)
    direction = torch.tensor([[1.0, 0, 0]], device=device)
    data = (
        torch.tensor([0, 1], device=device),
        torch.tensor([0], device=device, dtype=torch.int32),
        torch.tensor([0.2], device=device),
        torch.tensor([1.2], device=device),
        origin,
        direction,
        torch.zeros((1, 3), device=device),
        torch.ones((1, 1), device=device),
        torch.arange(8, device=device)[None],
        basis,
    )
    stats = torch.empty((1, 2), device=device)
    actual = CornerIntegration.apply(
        density, color, high, background, data, degree, 3, stats
    )
    from src.lidar_ray_loss import trilinear_weights

    t = torch.tensor([0.2 + 1 / 6, 0.7, 1.2 - 1 / 6], device=device)
    weights = trilinear_weights(origin[:, None] + direction[:, None] * t[:, None])
    raw = (weights * density).sum(-1)
    tau = exp_linear_11(raw) * STEP_SZ_SCALE / 3
    before = torch.cat(
        (torch.zeros((1, 1), device=device), tau.cumsum(1)[:, :-1]), dim=1
    )
    w = before.neg().exp() * -torch.expm1(-tau)
    rgb = (
        0.5
        + 0.28209479177387814 * (weights @ color)
        + (basis[:, :degree, None] * high[:, :degree]).sum(1)[:, None]
    ).clamp_min(0)
    T = tau.sum(1).neg().exp()
    expected = torch.cat(
        (
            (w[..., None] * rgb).sum(1) + T[:, None] * background,
            (w * t).sum(1)[:, None],
            (w * t * t).sum(1)[:, None],
            (1 - T)[:, None],
        ),
        dim=1,
    )
    torch.testing.assert_close(actual[:, :6], expected, rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(stats[:, 0], w.sum(1), rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(
        stats[:, 1], (w * t).sum(1) / w.sum(1), rtol=2e-5, atol=2e-6
    )
    loss_weights = torch.tensor([[1.0, 0.7, -0.2, 0.03, 0.01, 0.2]], device=device)
    parameters = (density, color, high, background)
    reference_grad = torch.autograd.grad(
        (expected * loss_weights).sum(), parameters, retain_graph=True
    )
    fused_grad = torch.autograd.grad((actual[:, :6] * loss_weights).sum(), parameters)
    for fused, reference in zip(fused_grad, reference_grad):
        torch.testing.assert_close(fused, reference, rtol=2e-4, atol=2e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_subdivision_preserves_appearance_adam_and_checkpoint(tmp_path):
    from src.sparse_voxel_model import SparseVoxelModel
    from src.corner_scene import CornerScene
    from src.joint_training import (
        scene_optimizer,
        subdivide,
        save_scene,
        load_scene,
        JointSettings,
    )

    model = SparseVoxelModel(n_samp_per_vox=3)
    model.ijkl_init(
        np.zeros(3), 2.0, torch.tensor([[0, 0, 0]], device="cuda"), 1, density=0.25
    )
    scene = CornerScene(model)
    with torch.no_grad():
        model._corner_sh0.fill_(0.2)
        model._shs.fill_(0.01)
    optimizer = scene_optimizer(scene)
    sum(p.sum() for p in scene.parameters()).backward()
    optimizer.step()

    c2w = np.eye(4)[None]
    c2w[0, :3, 3] = [-0.5, -0.5, -2.0]
    pixels = np.array([[[0.0, 0.0]]])
    k = np.eye(3)
    before, _ = scene.render(c2w, pixels, k, 1)
    old_colors = model._corner_sh0.detach().clone()
    old_high = model._shs.detach().clone()
    old_moment = optimizer.state[model._corner_sh0]["exp_avg"].mean().clone()
    optimizer = subdivide(scene, optimizer, torch.tensor([True], device="cuda"))
    after, _ = scene.render(c2w, pixels, k, 1)
    assert model.num_voxels == 8
    torch.testing.assert_close(model._corner_sh0.mean(0), old_colors.mean(0))
    torch.testing.assert_close(model._shs.mean(0), old_high.mean(0))
    torch.testing.assert_close(
        optimizer.state[model._corner_sh0]["exp_avg"].mean(), old_moment
    )
    torch.testing.assert_close(
        after[:, [0, 1, 2, 5]], before[:, [0, 1, 2, 5]], atol=2e-5, rtol=2e-5
    )
    meta = dict(
        intrinsics=k.tolist(),
        image_size=[1, 1],
        frames=[dict(timestamp=0, image="unused")],
    )
    path = tmp_path / "scene.pt"
    save_scene(path, scene, meta, np.linalg.inv(c2w), JointSettings(steps=1), 1, 1)
    restored, state = load_scene(path)
    output, _ = restored.render(c2w, pixels, k, state["degree"])
    torch.testing.assert_close(output, after)
    # The inherited buffers must remain valid for another optimizer step.
    optimizer.zero_grad(set_to_none=True)
    sum(p.sum() for p in scene.parameters()).backward()
    optimizer.step()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_far_voxels_keep_near_geometry_and_roundtrip(tmp_path):
    from src.corner_scene import CornerScene, near_foreground
    from src.far_voxels import FarVoxels
    from src.joint_training import JointSettings, load_scene, save_scene
    from src.sparse_voxel_model import SparseVoxelModel

    model = SparseVoxelModel(n_samp_per_vox=3)
    model.ijkl_init(np.zeros(3), 2., torch.zeros((1, 3), device="cuda", dtype=torch.long),
                    1, density=.25)
    scene = CornerScene(model)
    c2w = np.eye(4)[None]
    c2w[0, :3, 3] = [-.5, -.5, -2.]
    k = np.eye(3)
    pixels = np.array([[[0., 0.], [2., 0.]]])
    reference, _ = scene.render(c2w, pixels, k)
    scene.far = FarVoxels(model)
    with torch.no_grad():
        scene.far.model._corner_sh0.fill_(.2)
    layered, _ = scene.render(c2w, pixels, k, separate_rgb_gradients=True)
    assert near_foreground(layered).tolist() == [True, False]
    torch.testing.assert_close(layered[:, 3:], reference[:, 3:])
    assert (layered[1, :3] > reference[1, :3]).all()
    layered[1, :3].sum().backward()
    assert not model._geo_grid_pts.grad.any()
    assert not model._corner_sh0.grad.any()
    assert scene.far.model._corner_sh0.grad.abs().sum() > 0

    meta = dict(intrinsics=k.tolist(), image_size=[2, 1], frames=[dict(timestamp=0, image="unused")])
    path = tmp_path / "scene.pt"
    save_scene(path, scene, meta, np.linalg.inv(c2w), JointSettings(far_voxels=True), 1, 0)
    restored, _ = load_scene(path)
    output, _ = restored.render(c2w, pixels, k)
    torch.testing.assert_close(output, layered)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_native_image_gpu_backends_match_cpu_color_gradients():
    from src.corner_scene import CornerScene, camera_directions, near_foreground
    from src.far_voxels import FarVoxels
    from src.joint_training import photometric_loss, render_full_image
    from src.sparse_voxel_model import SparseVoxelModel

    model = SparseVoxelModel(n_samp_per_vox=3)
    model.ijkl_init(
        np.zeros(3), 2., torch.tensor([[0, 0, 0], [0, 0, 1]], device="cuda"),
        1, density=-2.5,
    )
    scene = CornerScene(model)
    scene.far = FarVoxels(model)
    generator = torch.Generator(device="cuda").manual_seed(1)
    with torch.no_grad():
        for coefficients in (model._corner_sh0, model._shs, scene.far.model._corner_sh0):
            coefficients.normal_(0, .05, generator=generator)

    width, height = 23, 19
    k = np.array([[19., 0., 10.3], [0., 17., 9.1], [0., 0., 1.]])
    c2w = np.eye(4)
    c2w[:3, 3] = [-.31, -.53, -2.2]
    c2w[:3, :3] = [[.96, 0., .28], [0., 1., 0.], [-.28, 0., .96]]
    pixels = np.stack(np.meshgrid(np.arange(width), np.arange(height)), axis=-1).reshape(1, -1, 2)
    rays = camera_directions(k, width, height, model._geo_grid_pts.device)
    target = torch.rand((height * width, 3), device="cuda", generator=generator)
    parameters = (*scene.parameters(), scene.far.model._geo_grid_pts, scene.far.model._corner_sh0)

    def gradients(output):
        mse, ssim = photometric_loss(output[:, :3], target, near_foreground(output),
                                    (1, height, width), True)
        return torch.autograd.grad(mse + .02 * (1 - ssim), parameters)

    expected, _ = scene.render(c2w[None], pixels, k, 2, separate_rgb_gradients=True)
    expected_gradients = gradients(expected)
    assert near_foreground(expected).any() and (~near_foreground(expected)).any()
    assert expected_gradients[1].abs().sum() > 0 and expected_gradients[-1].abs().sum() > 0
    tiles = scene.camera_tiles(c2w, k, width, height)
    for backend_tiles in (None, tiles):
        actual, _ = render_full_image(scene, c2w, rays, 2, 133, True, tiles=backend_tiles)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
        for actual_grad, expected_grad in zip(gradients(actual), expected_gradients):
            torch.testing.assert_close(actual_grad, expected_grad, atol=2e-7, rtol=2e-4)
