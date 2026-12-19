import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src import cross_view_color_level as selector
from src.corner_schedule import schedule


def test_automatic_only_for_formal_parent_grid():
    plan = schedule()
    assert plan["color_selection"] == dict(
        method="cross-view-mse-v1", levels=list(range(7))
    )
    assert plan["progressive_color"]


def test_pick_by_average_mse_and_reuse(tmp_path, monkeypatch):
    geometry = SimpleNamespace(max_level=4, extent=16.0, size=torch.tensor([2.0]))
    rays = SimpleNamespace(pixels=np.zeros((2, 2)), target=torch.zeros(2, 3))
    poses = np.zeros((2, 4, 4))
    args = (
        tmp_path,
        geometry,
        {},
        np.arange(2),
        poses,
        np.eye(3),
        [],
        rays,
        rays,
        schedule()["color_selection"],
    )
    monkeypatch.setattr(selector, "CoarseColorGrid", lambda g, l: l)

    def score(field, *args):
        if field is geometry:
            return [0.04, 0.04]
        if field == 1:
            # Taking the mean of PSNRs would incorrectly prefer this pair.
            return [0.001, 0.07]
        if field == 2:
            return [0.03, 0.03]
        raise ValueError("No supported stencils")

    monkeypatch.setattr(selector, "score_level", score)
    assert selector.select_level(*args) == 2
    report = json.loads((tmp_path / "color_level.json").read_text())
    assert len(report["scores"]) == 4 and "skipped" in report["scores"][3]
    monkeypatch.setattr(
        selector, "score_level", lambda *args: pytest.fail("Scored twice")
    )
    assert selector.select_level(*args) == 2
    poses[0, 0, 3] = 0.2
    with pytest.raises(ValueError, match="Incompatible"):
        selector.select_level(*args)


def test_fold_is_local_and_disjoint(monkeypatch):
    ids = np.arange(4)
    train = ids * 3 + 8
    images = [10, 11, 12, 13]
    table = np.arange(4)[:, None]
    rays = SimpleNamespace(
        ids=ids, target=torch.zeros(4, 3), pixels=np.zeros((4, 2)), scale=1.0
    )
    audit = SimpleNamespace(
        ids=ids, target=torch.ones(4, 3), pixels=np.ones((4, 2)), scale=1.0
    )

    def graph(field, meta, frames, poses, k, rgb):
        np.testing.assert_array_equal(frames, train[::2])
        np.testing.assert_array_equal(poses, table[::2])
        assert rgb == [10, 12]
        return object()

    monkeypatch.setattr(selector, "surface_graph", graph)
    monkeypatch.setattr(selector, "constrain", lambda *args: None)

    def fit(photo, poses):
        np.testing.assert_array_equal(photo.ids, [0, 2])
        assert not photo.target.any()
        return (0,)

    monkeypatch.setattr(selector.CornerPhoto, "fit", fit)
    monkeypatch.setattr(
        selector.CornerPhoto, "predict", lambda p, *args: (torch.zeros_like(p.target),)
    )
    b, _, err = selector.cross_view_fold(
        None, {}, train, table, None, images, rays, audit, 0
    )
    np.testing.assert_array_equal(b.ids, [1, 3])
    assert (err == -1).all()
