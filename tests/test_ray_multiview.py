from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.ray_multiview import SurfaceTracks, draw_sources, surface_observations
from src.soft_rig_ba import se_exp


def example():
    y, x = np.indices((48, 48))
    image = np.stack((x + 2 * y, 2 * x + y, 2 * x + 3 * y), -1)
    images = torch.tensor(np.stack([image, image + 8, image + 14]), dtype=torch.uint8)
    k = np.array([[45.0, 0.0, 18.0], [0.0, 45.0, 18.0], [0.0, 0.0, 1.0]])
    xyz = np.array([[0.11, 0.16, 4.0], [0.18, 0.15, 5.0], [0.04, 0.13, 4.2]])
    views = np.array([[0, 1, 2], [2, -1, 1], [1, 0, -1]])
    poses = se_exp(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.03, 0.02, 0.0],
            [0.0, 0.0, 0.0, 0.05, 0.06, 0.0],
        ]
    )
    return SurfaceTracks(images, torch.arange(3) + 1, (48, 48), k, xyz, views, 7.0, 0.06), poses


def test_schur_blocks_and_cost_gradient():
    f, poses = example()
    cost, h, g = f.reduced_equations(poses, True)
    rgb, valid, J = f.project(poses, True)
    assert valid.all() and cost > 0
    A = torch.zeros((len(f.p), 3, 18), dtype=torch.float64)
    for i, j in enumerate(f.ids):
        A[i, :, 6 * j : 6 * j + 6] = J[i]
    for p in range(f.npoints):
        use = f.p == p
        w = f.weights[use]
        A[use] -= (w[:, None, None] * A[use]).sum(0) / w.sum()
    A = A.reshape(-1, 18)
    reference = A.T @ (f.weights.repeat_interleave(3)[:, None] * A)
    np.testing.assert_allclose(h.toarray(), reference, atol=1e-12)
    assert np.linalg.norm(h.toarray()[:6, 6:]) > 0

    def evaluate(dx):
        return f.reduced_equations(se_exp(dx.reshape(-1, 6)) @ poses, False)[0]

    eps = 1.0e-6
    diff = [(evaluate(v) - evaluate(-v)) / (2 * eps) for v in np.eye(18) * eps]
    np.testing.assert_allclose(g, diff, atol=1.0e-9, rtol=1.0e-6)
    np.testing.assert_allclose(g.reshape(-1, 6).sum(0), np.reshape(diff, (-1, 6)).sum(0), atol=1.0e-9)


def test_visibility_loss_cannot_lower_trial_cost():
    f, poses = example()
    before = f.reduced_equations(poses, True)[0]
    poses[:, 0, 3] += 100.0
    assert f.reduced_equations(poses, False)[0] == before


def test_draw_exact_budget_from_existing_rays():
    ids = np.arange(5).repeat(1024)
    pixels = np.random.default_rng(78).integers(2, 92, (len(ids), 2))
    batch = SimpleNamespace(ids=ids, pixels=pixels)
    src, uv = draw_sources(batch, (94, 94), (750, 750), np.arange(5), 128, 42)
    assert np.bincount(src).tolist() == [128] * 5
    assert set(map(tuple, np.c_[src, uv])) <= set(map(tuple, np.c_[ids, pixels]))
    for off in ((0, 0), (1, 0), (0, 1), (1, 1)):
        x, y = np.floor((uv + off + 0.5) * 750 / 94).astype(int).T
        assert ((x // 8 + 3 * (y // 8) + src) % 8 != 0).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="SV ray helper loads CUDA")
def test_reject_occluded_and_unsupported_observations(monkeypatch):
    def trace(geo, o, endpoint):
        if len(o) == 2:
            rays = endpoint - o
            return np.c_[o + rays * (4 / rays[:, 2:]), np.zeros(2), np.ones(2)]
        assert len(o) == 4
        # Only the first point is visible to an extra camera.
        return np.c_[endpoint, [0.0, 0.6, 0.0, -0.6], [1.0, 1.0, 0.4, 1.0]]

    monkeypatch.setattr("src.ray_multiview.trace", trace)
    poses = np.repeat(np.eye(4)[None], 3, 0)
    k = np.array([[45.0, 0.0, 18.0], [0.0, 45.0, 18.0], [0.0, 0.0, 1.0]])
    xyz, views, stats = surface_observations(
        SimpleNamespace(far=32.0),
        poses,
        k,
        np.array([0, 0]),
        np.array([[12, 12], [13, 13]]),
        [-1, 1, 2, 3],
        (48, 48),
        (48, 48),
        np.arange(3),
    )
    assert views.tolist() == [[0, -1, 1, -1, -1]]
    assert len(xyz) == stats["points"] == 1 and stats["observations"] == 2
