import torch
from src.corner_variable_projection import CornerSystem


def test_coarse_color_cg_continues_on_poorly_conditioned_chain():
    # Neighboring observations share one corner. With weak regularization
    # 80 PCG steps leave this chain above the unchanged stationarity limit.
    n = 160
    i = torch.arange(n - 1)
    system = CornerSystem(i.repeat_interleave(2), torch.stack([i, i+1], 1).flatten(),
                          torch.ones(2*(n-1), dtype=torch.double), n-1, 1.e-5)
    y = torch.randn(n-1, 3, generator=torch.Generator().manual_seed(12), dtype=torch.double)
    x, e, _, rel = system.fit(y)
    assert rel < 0.002
    torch.testing.assert_close(e, system.a @ x - y)
    assert (system.at @ e + system.ridge*x).norm() < 0.002 * (system.at @ y).norm()


def test_corner_system_shared_vertices_and_duplicates():
    torch.manual_seed(11)
    rows = torch.tensor([0, 0, 0, 1, 1, 2, 2, 3, 3])
    cols = torch.tensor([7, 7, 11, 7, 21, 21, 11, 21, 11])
    a = torch.rand(len(rows), dtype=torch.double)
    y = torch.rand(4, 3, dtype=torch.double) - 0.5
    system = CornerSystem(rows, cols, a, 4, 0.03)
    x, e, loss, rel = system.fit(y)
    A = torch.zeros(4, 3, dtype=torch.double)
    A.index_put_((rows, torch.searchsorted(system.keys, cols)), a, accumulate=True)
    truth = torch.linalg.solve(
        A.T @ A + 0.03 * torch.eye(3, dtype=torch.double), A.T @ y
    )
    torch.testing.assert_close(x, truth)
    torch.testing.assert_close(e, A @ truth - y)
    torch.testing.assert_close(
        loss, 0.5 * ((A @ truth - y).square().sum() + 0.03 * truth.square().sum())
    )
    assert rel < 1e-8


def test_reduced_gradient_after_refitting():
    torch.manual_seed(5)
    A = torch.rand(16, 5, dtype=torch.float64)
    D = torch.randn_like(A)
    y = torch.randn(16, 3, dtype=A.dtype)
    rows, cols = torch.where(A > 0)

    def fit(t):
        return CornerSystem(rows, cols, (A + t * D).flatten(), 16, 0.03).fit(y)

    dc, e, _, _ = fit(0.0)
    gradient = (e * (D @ dc)).sum()
    eps = 1.0e-5
    fd = (fit(eps)[2] - fit(-eps)[2]) / (2 * eps)
    torch.testing.assert_close(gradient, fd, atol=1.0e-6, rtol=1.0e-6)


def test_corner_prior_preserves_unseen_vertices_and_refits_observed():
    from types import SimpleNamespace
    import numpy as np
    from src.corner_variable_projection import CornerPhoto

    g = torch.Generator().manual_seed(6)
    A = torch.rand(14, 8, generator=g, dtype=torch.double) / 8
    target = torch.rand(14, 3, generator=g, dtype=torch.double)
    prior = torch.rand(9, 3, generator=g, dtype=torch.double) - 0.5
    field = SimpleNamespace(model=SimpleNamespace(_geo_grid_pts=torch.zeros(9)))
    photo = CornerPhoto(field, None, np.arange(14), None, target, 1.0)
    photo.prior = prior
    photo.batches = lambda _: [
        (0, None, None, None, torch.arange(14), torch.arange(8).expand(14, 8), A, None)
    ]
    dc, e, loss = photo.fit(np.eye(4))
    expected = torch.linalg.solve(
        A.T @ A + photo.ridge * torch.eye(8, dtype=A.dtype),
        A.T @ (target - 0.5) + photo.ridge * prior[:8],
    )
    torch.testing.assert_close(dc[:8], expected)
    torch.testing.assert_close(dc[8], prior[8])
    torch.testing.assert_close(e, A @ expected - (target - 0.5))
    torch.testing.assert_close(
        loss,
        0.5
        * (
            e.square().sum() + photo.ridge * (expected - prior[:8]).square().sum()
        ).item(),
    )
