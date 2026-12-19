import numpy as np
import pytest

from src.corner_schedule import surface_pyramid
from src.visual_surface_graph import VisualTracks
from src import visual_surface_solver as solver


def test_fit_once_and_correct_only_the_surface_band():
    h, w = 11, 15
    v, u = np.mgrid[:h, :w]
    k = np.array([[8.0, 0.0, 7.0], [0.0, 8.0, 5.0], [0.0, 0.0, 1.0]])
    slope = -0.17
    band = 0.38 * np.exp(slope * (((v - 5) / 8) ** 2 + ((u - 7) / 8) ** 2))
    image = np.broadcast_to(band[None, :, :, None], (3, h, w, 3)).copy()
    original = image.copy()
    xyz = np.array([[x * 0.5, y * 0.5, 4.0] for y in range(-2, 3) for x in (-2, 0, 1, 2)])
    poses = np.repeat(np.eye(4)[None], 3, axis=0)
    poses[:, 0, 3] = [-1, 0, 1]
    tracks = VisualTracks(
        xyz,
        np.tile([0, 0, 1], (len(xyz), 1)),
        np.tile([0, 1, 2], (len(xyz), 1)),
        image,
        k,
        3,
        device="cpu",
    )
    fit = solver.radial_coeff(tracks, poses)
    assert fit["log_slope"] == pytest.approx(slope, abs=1e-12)
    solver.correct(tracks, fit["log_slope"])
    np.testing.assert_allclose(tracks.image.numpy(), 0.38, atol=1e-12)
    np.testing.assert_array_equal(image, original)
    poses[:, 0, 3] = 0
    assert solver.radial_coeff(tracks, poses)["log_slope"] == 0


def test_guard_checks_both_support_and_decrease_and_rolls_back_mlp(monkeypatch):
    class Tracks:
        def system(self, poses, tangent):
            return (1 if tangent else 3), 0.0, {}

    class Step:
        updates = 0

        def advance(self, poses, h, g, *args, **kwargs):
            self.updates += 1
            return h

        def apply(self, poses, raw, *args):
            return poses + raw, {}

    checks = iter([(-2.0, 0.94), (0.01, 1.0), (-1.0, 0.95)])

    def measure(*args):
        change, kept = next(checks)
        return dict(change_pct=change, kept=kept)

    monkeypatch.setattr(solver, "measure_trial", measure)
    seed = Step()
    result, pose, _, info = solver.guarded_step(seed, Tracks(), 0.0, 3, 0.5, surface_pyramid())
    assert seed.updates == 0 and result.updates == 1 and pose == 3
    assert [t["model"] for t in info["trials"]] == ["tangent", "combined", "rgb"]
    assert info["chosen"] == "rgb"
    checks = iter([(0.0, 1.0)] * 3)
    with pytest.raises(RuntimeError, match="No decreasing step"):
        solver.guarded_step(seed, Tracks(), 0.0, 3, 0.5, surface_pyramid())
    assert seed.updates == 0
