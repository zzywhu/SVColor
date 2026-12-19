import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy import sparse

from src.ray_multiview import RayMultiview, candidate_views
from src.soft_rig_ba import se_exp
from src.visual_pose_step import CameraStep, features
from src.visual_surface_graph import build, overlap, select_neighbors, VisualTracks
from src.visual_surface_start import restore_visual


def test_graph_neighbors_can_cross_parity_and_bridge():
    views = np.repeat([[0, 2, -1], [1, 3, -1], [3, 0, 2], [4, 2, -1]], 8, axis=0)
    G, report = overlap(views, 6)
    assert report["component_sizes"] == [5, 1]
    assert G[0, 2] == 16 and G[0, 3] == 8 and G[1, 2] == 0
    near = select_neighbors(G, np.arange(6)[:, None], 4)
    assert near.shape == (6, 4) and 3 in near[0] and np.all(near[5] == -1)
    p, j, _, width = candidate_views(
        np.array([0, 1, 2, 5]), np.array([True, False, True, True]), 6, (), near
    )
    assert width == 4 and np.all(j >= 0) and set(p) == {0, 2}
    assert set(j[p == 0]) == {2, 3}


def test_offset_mode_is_unchanged():
    p, j, c, width = candidate_views(np.array([0, 1, 2]), np.array([True, False, True]), 3, [-1, 1])
    assert width == 2 and p.tolist() == [0, 2] and c.tolist() == [1, 0] and j.tolist() == [1, 1]


def test_ray_graph_requires_unique_nonself_observers():
    geo = SimpleNamespace(minimum=torch.empty(0))
    images = [np.zeros((3, 3, 3), dtype=np.uint8)] * 2

    def make(graph, offsets=()):
        return RayMultiview(
            geo,
            images,
            [0, 1],
            (3, 3),
            rays=1,
            offsets=offsets,
            weight=1.0,
            delta=0.06,
            neighbors=graph,
        )

    ok = [[1, -1, -1], [0, -1, -1]]
    np.testing.assert_array_equal(make(ok).neighbors, ok)
    for malformed in ([[0], [0]], [[2], [0]], [[1, 1], [0, -1]], [[1], [-2]], [[1]], [1, 0]):
        with pytest.raises(ValueError):
            make(malformed)
    with pytest.raises(ValueError):
        make(ok, [1])


def test_graph_uses_visible_surface_not_acquisition_index(monkeypatch):
    def visibility(geo, origins, xyz):
        ok = origins[:, 0] < 0.2
        return np.c_[xyz, np.where(ok, 0.0, 1.0), np.ones(len(xyz))]

    monkeypatch.setattr("src.visual_surface_graph.trace", visibility)
    poses = np.repeat(np.eye(4)[None], 4, axis=0)
    poses[:, 0, 3] = [0.0, -0.3, -0.1, -0.12]
    pts = np.tile([0.0, 0.0, 5.0], (1100, 1))
    k = np.array([[30.0, 0.0, 18.0], [0.0, 30.0, 18.0], [0.0, 0.0, 1.0]])
    _, _, views = build(
        SimpleNamespace(minimum=torch.empty(0)),
        poses,
        k,
        np.array([36, 36]),
        pts,
        np.tile([0.0, 0.0, 1.0], (len(pts), 1)),
        44,
    )
    assert len(views) == 1100 and set(np.unique(views)) == {-1, 0, 2, 3}


def test_surface_pair_system_has_correct_projected_gradient():
    y, x = np.indices((36, 36))
    image = np.stack((x, y, x + y), axis=2) / 80.0
    k = np.array([[30.0, 0.0, 18.0], [0.0, 30.0, 18.0], [0.0, 0.0, 1.0]])
    xyz = np.array([[0.25, 0.25, 3.0], [0.33, -0.15, 3.0], [0.11, 0.22, 3.0]])
    poses = np.repeat(np.eye(4)[None], 3, axis=0)
    poses[:, 0, 3] = [0.01, 0.03, 0.04]
    graph = VisualTracks(
        xyz,
        np.tile([0.0, 0.0, 1.0], (len(xyz), 1)),
        np.array([[0, 1, 2], [2, 0, -1], [1, 2, 0]]),
        np.stack([image] * 3),
        k,
        len(poses),
        device="cpu",
    )
    H, g, stat = graph.system(poses)
    assert stat["covered"] == 3
    np.testing.assert_allclose(H.toarray(), H.T.toarray(), atol=1.0e-12)
    assert np.linalg.eigvalsh(H.toarray())[0] > -1.0e-10
    assert np.linalg.norm(H.toarray()[:6, 6:]) > 0
    # Evaluate the same robust-weight-frozen objective with independent color elimination.
    w = graph.weights.numpy()

    def energy(d):
        v = se_exp(d.reshape(3, 6)) @ poses
        q = np.einsum("nij,nj->ni", v[graph.ids, :3, :3], graph.xyz.numpy()) + v[graph.ids, :3, 3]
        xy = q[:, :2] * 30.0 / q[:, 2:] + 18.0
        rgb = np.column_stack((xy, xy.sum(1))) / 80.0
        cost = 0.0
        for t in range(3):
            use = graph.p.numpy() == t
            mean = np.average(rgb[use], axis=0, weights=w[use])
            cost += np.sum(w[use, None] * (rgb[use] - mean) ** 2)
        return cost / 2

    numerical = np.array([(energy(d) - energy(-d)) / 2.0e-6 for d in np.eye(18) * 1.0e-6])
    np.testing.assert_allclose(g, numerical, atol=1.0e-10)


def test_neural_step_retains_independent_motion_without_rig():
    # Identical input cameras have identical network predictions. Opposite
    # observation gradients must still produce distinct increments.
    poses = np.repeat(np.eye(4)[None], 2, axis=0)
    assert np.isfinite(features(poses)).all()
    solver = CameraStep(poses, neural=True, device="cpu", variation=0.025)
    g = np.array([1.0, 0.0, 0.1, 0.0, 1.0, 0.0, -1.0, 0.0, 0.1, 0.0, -1.0, 0.0])
    H = sparse.eye(12, format="csr")
    before = solver.net(solver.x).detach().numpy()
    dx = solver.advance(poses, H, g, 3, 0.001, 0.001, units=np.ones(6))
    after = solver.net(solver.x).detach().numpy()
    assert not np.allclose(before, after)
    assert dx[0, 0] < 0 < dx[1, 0] and dx[0, 4] < 0 < dx[1, 4] and (dx[:, 2] < 0).all()
    p, _ = solver.apply(poses, dx, 3, 1.0, 10.0)
    assert np.allclose(np.linalg.det(p[:, :3, :3]), 1.0)
    dx = solver.advance(p, H, g, 4, 0.0001, 0.0001, units=np.ones(6))
    p2, _ = solver.apply(p, dx, 4, 1.0, 10.0)
    np.testing.assert_allclose(np.linalg.inv(p2)[:, :3, 3], np.linalg.inv(p)[:, :3, 3], atol=1.0e-12)


def test_neural_dual_step_matches_full_parameter_solve_at_initialization():
    # At initialization only the head has nonzero derivatives. Its finite
    # update is exactly linear, so the network and local steps can be solved
    # explicitly in a tiny example and compared to the Schur-style solve.
    n = 3
    poses = np.repeat(np.eye(4)[None], n, axis=0)
    poses[:, 0, 3] = [0.0, 0.2, -0.4]
    solver = CameraStep(poses, neural=True, device="cpu", width=4)
    J = solver.jacobian(6).detach().double().numpy()
    local = np.tile([0.01] * 3 + [0.005] * 3, n)
    A = np.column_stack((J / np.sqrt(n), np.diag(np.sqrt(local))))
    rhs = np.linspace(-1.0, 2.0, n * 6)
    # H = I yields 0.02 ordinary damping, plus 0.01 parameter damping.
    full = 1.02 * (A.T @ A) + 0.01 * np.eye(A.shape[1])
    target = A @ np.linalg.solve(full, -A.T @ rhs)
    raw = solver.advance(poses, sparse.eye(n * 6, format="csr"), rhs, 3, 0.01, 0.005, units=np.ones(6))
    np.testing.assert_allclose(raw.ravel(), target, rtol=1.0e-4, atol=2.0e-5)


def test_visual_handoff_only_accepts_original_cameras_and_unmodified_checkpoint(tmp_path):
    mid = tmp_path / "mid"
    mid.mkdir()
    orig = tmp_path / "original"
    orig.mkdir()
    seed = np.repeat(np.eye(4)[None], 2, axis=0)
    updated = seed.copy()
    updated[:, 0, 3] = [0.5, -0.3]
    train = np.arange(2)
    np.save(orig / "poses.npy", seed)
    np.savez(mid / "poses_000.npz", poses=seed, train_ids=train)
    last = mid / "poses_001.npz"
    np.savez(last, poses=updated, train_ids=train)
    rows = [dict(round=i, rig_mode="off") for i in range(2)]
    marker = dict(
        round=1,
        seed=hashlib.sha256((orig / "poses.npy").read_bytes()).hexdigest(),
        final=hashlib.sha256(last.read_bytes()).hexdigest(),
    )
    (tmp_path / "coarse_log.json").write_text(json.dumps(rows))
    (tmp_path / "coarse_complete.json").write_text(json.dumps(marker))
    state = SimpleNamespace(camera=seed, mount=None)
    assert restore_visual(tmp_path, train, state) == rows
    np.testing.assert_array_equal(state.camera, updated)
    with pytest.raises(AssertionError):
        restore_visual(tmp_path, train, state)
    state.camera = seed
    state.mount = np.eye(4)
    with pytest.raises(ValueError):
        restore_visual(tmp_path, train, state)
    state.mount = None
    np.savez(last, poses=seed, train_ids=train)
    with pytest.raises(ValueError):
        restore_visual(tmp_path, train, state)
