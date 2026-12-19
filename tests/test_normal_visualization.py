from types import SimpleNamespace

import torch

from src.normal_visualization import display_surface, range_bgr, rendered_normal_rgb, median_normal_rgb


def test_display_range_uses_metric_distance_and_preserves_depth():
    z = torch.tensor([[30., 31., 24., 2., float('nan'), float('inf'), 0.]])
    original = z.clone()
    rays = torch.zeros((3, *z.shape))
    rays[2] = 1
    rays[0, 0, 2] = 1
    supported = torch.ones_like(z, dtype=torch.bool)
    supported[0, 3] = False
    camera = SimpleNamespace(compute_rd=lambda device: rays)
    distance, valid = display_surface(camera, z, supported)
    assert valid.tolist() == [[True, False, False, False, False, False, False]]
    color = range_bgr(distance, valid)
    assert color[0, 0].any() and not color[0, 1:].any()
    torch.testing.assert_close(z, original, equal_nan=True)


def test_ggs_palette_world_orientation_opacity_and_missing_depth():
    # Camera faces world +X. In world RGB a front-facing plane maps to cyan.
    axis = torch.tensor([1., 0., 0.])[:, None, None].expand(3, 5, 5)
    cam = SimpleNamespace(compute_rd=lambda device: axis, depth2normal=lambda depth: axis)
    raw = .75 * axis
    raw[:, 1, 2] *= -1
    raw[:, 3, 2] *= .5  # Different normals along a ray reduce saturation.
    pkg = dict(normal=raw, T=torch.full((1, 5, 5), .25), depth=torch.ones(3, 5, 5))
    valid = torch.ones(5, 5, dtype=torch.bool)
    valid[0, 0] = False
    old_normal = raw.clone()
    density = rendered_normal_rgb(cam, pkg, valid)
    depth = median_normal_rgb(cam, pkg, valid)
    torch.testing.assert_close(density[:, 2, 2], torch.tensor([0., .5, .5]))
    torch.testing.assert_close(density[:, 1, 2], density[:, 2, 2])
    torch.testing.assert_close(density[:, 3, 2], torch.tensor([.25, .5, .5]))
    torch.testing.assert_close(depth[:, 2, 2], torch.tensor([.125, .5, .5]))
    assert not density[:, 0, 0].any() and not depth[:, 0, :].any()
    torch.testing.assert_close(raw, old_normal)
