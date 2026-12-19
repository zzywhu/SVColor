from types import SimpleNamespace
import numpy as np
import torch
from src.surface_curvature_dc import triplets, constrain
from src.corner_variable_projection import CornerPhoto


def test_stencil_uses_supported_tangent_edges_and_protects_texture():
    keys = torch.arange(12).unfold(0, 8, 4)
    normal = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
    color = torch.zeros(12, 3)
    mass = torch.ones(12)
    ids, w = triplets(keys, normal, mass, color)
    torch.testing.assert_close(ids, torch.arange(12).reshape(3, 4).T)
    torch.testing.assert_close(w, torch.ones(4))
    color[8] = 1
    assert triplets(keys, normal, mass, color)[1][0] < 0.01
    assert not len(triplets(keys, normal.flip(1), mass, color)[0])
    normal[1] *= -1
    assert not len(triplets(keys, normal, mass, color)[0])
    normal[1] *= -1
    mass[6] = 0
    assert len(triplets(keys, normal, mass, color)[0]) == 3


def test_eliminated_stencil_loss_and_gradient():
    g = torch.Generator().manual_seed(501)
    a = torch.rand(13, 8, dtype=torch.double, generator=g)
    j = torch.randn(13, 8, dtype=torch.double, generator=g)
    rgb = torch.rand(13, 3, dtype=torch.double, generator=g)
    field = SimpleNamespace(model=SimpleNamespace(_geo_grid_pts=torch.zeros(8)))
    graph = (torch.tensor([[1, 3, 6]]), torch.ones(1, dtype=torch.double))

    def evaluate(t):
        p = CornerPhoto(field, None, np.arange(len(a)), None, rgb, 1.0)
        p.batches = lambda _: [
            (
                0,
                None,
                None,
                None,
                torch.arange(len(a)),
                torch.arange(8).expand(len(a), 8),
                a + t * j,
                None,
            )
        ]
        return constrain(p, graph, 0.03).fit(np.eye(4))

    dc, e, cost = evaluate(0.0)
    penalty = (dc[1] - 2 * dc[3] + dc[6]).square().sum()
    torch.testing.assert_close(e, a @ dc + 0.5 - rgb)
    torch.testing.assert_close(
        torch.tensor(cost, dtype=a.dtype),
        0.5 * (e.square().sum() + 0.03 * (dc.square().sum() + penalty)),
    )
    eps = 1.0e-5
    assert (
        abs(
            (e * (j @ dc)).sum().item()
            - (evaluate(eps)[2] - evaluate(-eps)[2]) / (2 * eps)
        )
        < 1.0e-6
    )
