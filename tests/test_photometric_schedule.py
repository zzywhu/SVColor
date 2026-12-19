import numpy as np
import pytest

from src.photometric_schedule import PhotometricSchedule
from src.soft_rig_ba import State


def window(c, start=17., slope=0., accepted=4):
    for i in range(c.block):
        result = c.update(start + slope*i, accepted, None)
    return result


def test_per_level_reset_and_no_round_deadline():
    c = PhotometricSchedule(2)
    for i in range(30):
        assert window(c, start=17.+i*.1, slope=.025)["transition"] == "stay"
    for level in [2, 1, 0]:
        assert c.level == level
        assert window(c, 20.)["transition"] == "stay"
        info = window(c, 20.)
        assert info["reason"] == "stable"
        assert info["transition"] == ("refine" if level else "densify")
    assert c.dense and not c.done


def test_stall_requires_repeated_windows_without_improvement():
    c = PhotometricSchedule(1)
    for _ in range(4):
        assert window(c, slope=.03)["transition"] == "stay"
    info = window(c, slope=.03)
    assert info["transition"] == "refine" and info["reason"] == "plateau"
    assert c.level == 0 and c.stale == 0


def test_fixed_dense_tail_even_when_still_improving():
    c = PhotometricSchedule(0, fixed_tail=True)
    window(c)
    window(c)
    for i in range(32):
        info = c.update(17.+.04*i, 4, State(np.eye(4)[None], None, None, None))
        assert c.done == (i == 31)
    assert info["reason"] == "fixed_tail" and len(c.tail) == 32


def test_dense_stopping_and_sliding_mean():
    c = PhotometricSchedule(0)
    window(c)
    window(c)
    assert c.dense
    for i in range(40):
        pose = np.eye(4)[None]
        pose[0, 0, 3] = i
        info = c.update(17.+.04*min(i, 32), 4, State(pose, None, None, None))
        assert c.done == (i == 39)
    assert info["transition"] == "stop" and len(c.tail) == 32
    assert c.mean_state(None).camera[0, 0, 3] == pytest.approx(np.mean(np.arange(8, 40)))


def test_bad_scores_and_rejected_updates_are_not_convergence():
    c = PhotometricSchedule(1)
    with pytest.raises(ValueError):
        c.update(np.nan, 1, None)
    window(c, accepted=0)
    with pytest.raises(RuntimeError):
        window(c, accepted=0)


def test_short_patience_uses_two_stale_blocks_and_keeps_dense_average():
    c = PhotometricSchedule(1, patience=2)
    # Identical block MSE, nonzero within-block slopes.
    for expected in ("refine", "densify"):
        assert window(c, slope=.04)["stale_blocks"] == 0
        assert window(c, slope=.04)["stale_blocks"] == 1
        info = window(c, slope=.04)
        assert info["transition"] == expected and info["reason"] == "plateau"
    for _ in range(7):
        assert window(c, slope=.04)["transition"] == "stay"
    assert window(c, slope=.04)["transition"] == "stop"
    assert len(c.tail) == 32
