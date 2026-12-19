import numpy as np
import pytest
from PIL import Image

from src.ba_replay import GifStream, replay_views, replay_size


def test_stream_and_restart_preserve_static_column_and_exact_frame_count(tmp_path):
    path = tmp_path / "results/ba_progress.gif"
    ref = np.full((59, 213, 3), (12, 20, 185), dtype=np.uint8)
    render = np.full_like(ref, (37, 192, 6))
    projection = np.full_like(ref, (192, 27, 22))
    gif = GifStream(path, ref, 136)
    last = None
    for step in range(1, 97):
        if step in (17, 33):
            # Simulate an interruption past a checkpoint, before the next one.
            gif.append(step, projection, render)
            gif = GifStream(path, ref, 136, last)
        last = dict(round=step, **gif.append(step, render, projection))
    assert list(path.parent.iterdir()) == [path]
    with Image.open(path) as result:
        assert result.n_frames == 96
        assert result.size == (639, 59)
        assert result.info["loop"] == 0
        for step in range(96):
            result.seek(step)
            assert result.info["duration"] == 100
            frame = np.asarray(result.convert("RGB"))
            np.testing.assert_allclose(
                frame[0, [100, 300, 550]],
                [[185, 20, 12], [6, 192, 37], [22, 27, 192]],
                atol=5,
            )


def test_stream_rejects_missing_round_or_wrong_view(tmp_path):
    ref = np.zeros((60, 200, 3), np.uint8)
    path = tmp_path / "progress.gif"
    stream = GifStream(path, ref, 8)
    with pytest.raises(ValueError, match="Nonconsecutive"):
        stream.append(2, ref, ref)
    record = stream.append(1, ref, ref)
    with pytest.raises(ValueError, match="view changed"):
        GifStream(path, ref, 16, dict(round=1, **record))


def test_replay_rows_use_distinct_holdouts():
    assert replay_views(np.arange(0, 270, 8), [0, 134, 269]) == [0, 136, 264]
    assert replay_views(np.arange(0, 400, 8), [1, 137, 273]) == [0, 136, 272]
    assert replay_views([0, 8, 16, 24], [0, 1, 2]) == [0, 8, 16]
    assert replay_views([0, 8], [0, 5, 10]) == [0, 8]
    assert replay_size(1080, 1440) == (240, 320)
    assert replay_size(240, 120) == (240, 120)


def test_replay_avoids_returning_to_same_image():
    ids = np.arange(0, 270, 8)
    images = {
        i: np.full((40, 50, 3), value, np.uint8)
        for i, value in [(0, 10), (136, 250), (200, 120), (264, 10)]
    }
    assert replay_views(ids, [0, 134, 269], images) == [0, 136, 200]
    images[264][:] = 130
    assert replay_views(ids, [0, 134, 269], images) == [0, 136, 264]


def test_three_rows_compact_grid_preserves_each_view_on_resume(tmp_path):
    def panels(start):
        return np.vstack(
            [np.full((512, 640, 3), start + 10 * row, np.uint8) for row in range(3)]
        )

    path = tmp_path / "ba_progress.gif"
    views = [0, 136, 264]
    ref, render, projection = map(panels, (20, 90, 180))
    stream = GifStream(path, ref, views)
    first = dict(round=1, **stream.append(1, render, projection))
    assert first["gif_views"] == views
    stream.append(2, render, projection)
    with pytest.raises(ValueError, match="view changed"):
        GifStream(path, ref, views[::-1], first)
    resumed = GifStream(path, ref, views, first)
    resumed.append(2, projection, render)
    with Image.open(path) as gif:
        assert gif.size == (960, 768) and gif.n_frames == 2
        for i, base in enumerate(([20, 90, 180], [20, 180, 90])):
            gif.seek(i)
            rgb = np.asarray(gif.convert("RGB"))
            for row in range(3):
                for col in range(3):
                    tile = rgb[row * 256 : (row + 1) * 256, col * 320 : (col + 1) * 320]
                    assert np.max(abs(tile.astype(int) - (base[col] + 10 * row))) <= 5


def test_reference_changes_only_at_pyramid_boundaries(tmp_path):
    from src.ba_replay import BAReplay
    from src.camera_image_pyramid import display_target

    path = tmp_path / "levels.gif"
    replay = object.__new__(BAReplay)
    replay.shape = (48,80)
    stripes = np.zeros((48,80,3), np.uint8)
    stripes[:,::2] = 255
    render = np.full_like(stripes,255)
    projection = np.zeros_like(stripes)
    replay.gif = GifStream(path, stripes, [0])
    last = None
    for step in range(1,6):
        if step == 1:
            replay.set_reference([display_target(stripes, (20,12))])
        if step == 3:
            replay.gif = GifStream(path, stripes, [0], last)
        if step == 4:
            replay.set_reference([display_target(stripes, (80,48))])
        last = dict(round=step, **replay.gif.append(step, render, projection))
    with Image.open(path) as gif:
        assert gif.n_frames == 5
        for i in range(5):
            gif.seek(i)
            a,b,c = np.hsplit(np.asarray(gif.convert("RGB")), 3)
            np.testing.assert_allclose(a, 128 if i<3 else stripes, atol=3)
            assert b.min()==255 and c.max()==0
