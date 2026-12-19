import torch
import pytest

from src.coarse_color_grid import CoarseColorGrid


class Grid:
    max_level = 3
    extent = 8.
    root_min = [-4., -4., -4.]
    minimum = torch.tensor([[0., 0., 0.], [1., 0., 0.], [2., 0., 0.]])
    size = torch.ones((3, 1))

    def quadrature(self, origin, direction, intervals, *, return_distances):
        assert return_distances
        return self.result


def test_parent_color_grid_shares_faces_and_preserves_density():
    geometry = Grid()
    field = CoarseColorGrid(geometry, 1)
    assert field.color_count == 12
    torch.testing.assert_close(field.keys[0], field.keys[1])
    torch.testing.assert_close(field.keys[1, 4:], field.keys[2, :4])
    o = torch.tensor([[.0, .3, .5]], requires_grad=True)
    d = torch.tensor([[1., 0., 0.]], requires_grad=True)
    t = torch.tensor([[.5], [1.5], [2.5]])
    geometry.result = (torch.tensor([[.2], [.4], [.3]]), torch.tensor([.1]), t)
    intervals = (torch.tensor([0, 3]), torch.zeros(3, dtype=torch.long), torch.arange(3))
    w, mass, trans = field.quadrature(o, d, intervals)
    assert mass is geometry.result[0] and trans is geometry.result[1]
    torch.testing.assert_close(w.sum(-1), torch.ones_like(t))
    # The coarse interpolation must reproduce an affine color function and its gradient.
    rgb = torch.zeros(field.color_count)
    rgb[field.keys[0, 4:]] = 2.
    rgb[field.keys[2, 4:]] = 4.
    value = (w * rgb[field.keys][:, None]).sum(-1)
    torch.testing.assert_close(value, t)
    value.sum().backward()
    torch.testing.assert_close(o.grad, torch.tensor([[3., 0., 0.]]))
    torch.testing.assert_close(d.grad, torch.tensor([[4.5, 0., 0.]]))


def test_mixed_depth_grid_shares_coincident_corners():
    geometry = Grid()
    geometry.minimum = torch.tensor([[-2., 0., 0.], [0., 0., 0.], [1., 0., 0.]])
    geometry.size = torch.tensor([[2.], [1.], [1.]])
    field = CoarseColorGrid(geometry, 1)
    assert field.color_count == 15
    torch.testing.assert_close(field.keys[1], field.keys[2])
    assert field.keys[0, 4] == field.keys[1, 0]
    torch.testing.assert_close(field.color_sizes, 2 * geometry.size)
    assert (field.color_min <= geometry.minimum).all()
    assert (field.color_min + field.color_sizes >= geometry.minimum + geometry.size).all()


def test_parent_color_grid_rejects_invalid_levels():
    geometry = Grid()
    with pytest.raises(ValueError, match="parent level"):
        CoarseColorGrid(geometry, 0)
