from types import SimpleNamespace

import numpy as np
import pytest

from src.corner_sampling import balanced_indices, grid_candidates, grid_ids, sampling_grid


@pytest.mark.parametrize("size", [(750, 750), (1500, 500), (47, 47), (720, 1280), (13, 10)])
def test_random_proposals_cover_the_image(size):
    rng = np.random.default_rng(9208)
    grid = sampling_grid(size, 1024)
    if size == (750, 750):
        assert grid == (32, 32)
    uv = grid_candidates(rng, size, 3, 1024)
    assert uv.shape == (3, 5120, 2)
    assert (uv >= 2).all() and (uv < np.asarray(size)-2).all()
    np.testing.assert_array_equal(uv, grid_candidates(np.random.default_rng(9208), size, 3, 1024))
    assert not np.array_equal(uv, grid_candidates(rng, size, 3, 1024))
    for cells in grid_ids(uv, size, grid):
        counts = np.bincount(cells)
        assert len(counts) == np.prod(grid) and counts.min() >= 5 and np.ptp(counts) <= 1


def test_fully_supported_views_have_one_then_two_samples_per_cell():
    size, grid = (750, 750), (32, 32)
    n = 3
    prev = None
    for seed in (9208, 109208):
        rng = np.random.default_rng(seed)
        pixels = grid_candidates(rng, size, n, 1024)
        mask = np.ones(pixels.shape[:2], dtype=bool)
        i, j = balanced_indices(rng, pixels, mask, size, grid, 1024, prev)
        np.testing.assert_array_equal(i, np.arange(n).repeat(1024))
        for frame in range(n):
            uv = pixels[i, j][i == frame]
            np.testing.assert_array_equal(np.sort(grid_ids(uv, size, grid)), np.arange(1024))
            if prev is not None:
                both = np.concatenate([uv, prev.pixels[prev.ids == frame]])
                assert len(np.unique(both, axis=0)) == 2048
        prev = SimpleNamespace(ids=i, pixels=pixels[i, j])


def test_invalid_cells_and_first_draw_are_accounted_for():
    size, grid = (750, 750), (32, 32)
    rng = np.random.default_rng(91)
    pixels = grid_candidates(rng, size, 3, 1024)
    cells = grid_ids(pixels, size, grid)
    valid = cells < 700
    valid[1] = False
    i, j = balanced_indices(rng, pixels, valid, size, grid, 1024)
    assert valid[i,j].all() and set(i.tolist()) == {0, 2}
    for frame in [0, 2]:
        assert set(np.bincount(cells[i,j][i==frame])) == {1, 2}
    previous = SimpleNamespace(ids=i, pixels=pixels[i,j])
    i2, j2 = balanced_indices(rng, pixels, np.ones_like(valid), size, grid, 1024, previous)
    for frame in [0, 2]:
        counts = np.bincount(np.r_[cells[i,j][i==frame], cells[i2,j2][i2==frame]])
        assert (counts == 2).all()
    assert not set(zip(i,j)).intersection(zip(i2,j2))


def test_repeated_coordinate_only_when_distinct_pixels_run_out():
    rng = np.random.default_rng(1)
    pixels = np.array([[[2, 2], [2, 2], [3, 3], [2, 4], [5, 5]]])
    mask = np.array([[True, True, True, True, False]])
    for count in [3, 4]:
        i, j = balanced_indices(rng, pixels, mask, (10, 10), (2, 2), count)
        assert len(i) == count and len(np.unique(pixels[i,j], axis=0)) == 3
        assert mask[i, j].all()
