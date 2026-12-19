import torch
from types import SimpleNamespace

from src.corner_variable_projection import CornerSystem
from src.hierarchical_dc import Detail
from src.virtual_color_refinement import (above_uniform, budget_prefix, ray_leverage,
                                         refit_sensitivity, view_diversity, projected_support)


def test_view_diversity_combines_repeated_rays_and_downweights_single_view():
    leaf = torch.tensor([0, 1, 0, 1, 2, 2, 1])
    cam = torch.tensor([10, 11, 10, 12, 111, 112, 11])
    votes = torch.tensor([.1, .2, .9, .5, .75, .25, .3])
    d = view_diversity(leaf, cam, votes, 4)
    torch.testing.assert_close(d, torch.tensor([0., .5, .375, 0.]))
    size = torch.full((4,), .1)
    support = projected_support(size, torch.tensor([-1., 10., 25., 50.]), 500.)
    torch.testing.assert_close(support, torch.tensor([0., 1., 1., .25]))


def test_multi_level_shared_vertices_and_budget():
    # Two length-2 cells sharing x=2. One length-1 neighbor touches y=2.
    field = SimpleNamespace(keys=torch.zeros(3, 8), root_min=[0, 0, 0], extent=4., max_level=2,
                            minimum=torch.tensor([[0., 0., 0.], [2., 0., 0.], [0., 2., 0.]]),
                            size=torch.tensor([[2.], [2.], [1.]]))
    active = torch.ones(3, dtype=torch.bool)
    d = Detail.from_mask(field, active)
    assert d.lookup[0, 22] == d.lookup[1, 4] > 0
    assert d.lookup[0, 16] == 0  # (1,2,1) already a native fine corner
    assert d.lookup[2, 13] > 0 and d.lookup[0, 13] != d.lookup[2, 13]
    prefix = budget_prefix(d.lookup, torch.tensor([2, 0, 1]), 19)
    assert prefix.tolist() == [2]
    assert Detail.from_mask(field, torch.tensor([False, False, True])).count == 20


def test_corner_budget_counts_only_new_shared_vertices():
    lookup = torch.tensor([[0, 1, 2], [1, 2, 0], [3, 0, 2], [3, 4, 5]])
    order = torch.tensor([1, 0, 2, 3])
    assert budget_prefix(lookup, order, 1).tolist() == []
    assert budget_prefix(lookup, order, 2).tolist() == [1, 0]
    assert budget_prefix(lookup, order, 3).tolist() == [1, 0, 2]
    assert budget_prefix(lookup, order, 5).tolist() == order.tolist()


def test_leverage_is_normalized_per_camera_and_handles_singular_poses():
    jac = torch.randn(24, 3, 6, dtype=torch.double, generator=torch.Generator().manual_seed(33))
    ids = torch.arange(24) % 3
    jac[ids == 1, :, 4:] = 0
    jac[ids == 2] = 0
    scores = ray_leverage(jac, ids)
    torch.testing.assert_close(scores, ray_leverage(jac * 5, ids))
    total = torch.zeros(3, dtype=jac.dtype).index_add_(0, ids, scores)
    torch.testing.assert_close(total, jac.new_tensor([6., 4., 0.]))


def test_uniform_knee_excludes_ineligible_and_has_no_flat_tail():
    s = torch.tensor([1., 0., 10., 0., 1., 50.])
    mask = torch.arange(6) < 5
    assert above_uniform(s, mask).tolist() == [False, False, True, False, False, False]
    assert not above_uniform(torch.ones_like(s), mask).any()
    assert not above_uniform(s, ~torch.ones_like(mask)).any()


def test_refit_matches_dense_projection_and_ignores_singular_directions():
    rng = torch.Generator().manual_seed(31)
    jac = torch.randn(12, 3, 6, dtype=torch.double, generator=rng)
    jac[:, :, 5] = 0
    a = torch.randn(12, 5, dtype=torch.double, generator=rng)
    row, col = a.nonzero(as_tuple=True)
    system = CornerSystem(row, col, a[row, col], 12, .03)
    actual = refit_sensitivity(jac, torch.zeros(12, dtype=torch.long), system)
    proj = torch.eye(12) - a @ torch.linalg.solve(a.T @ a + .03 * torch.eye(5), a.T)
    h_inv = torch.linalg.pinv(jac.flatten(0, 1).T @ jac.flatten(0, 1))
    filtered = (proj @ jac.flatten(1)).view_as(jac)
    expected = ((filtered @ h_inv) * filtered).sum((1, 2))
    torch.testing.assert_close(actual, expected, atol=1.e-8, rtol=1.e-6)
