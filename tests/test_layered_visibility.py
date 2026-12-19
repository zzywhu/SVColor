import numpy as np
import torch

from src.layered_visibility import consensus, unblocked


def test_reliable_occluders_veto_color_even_with_pixel_visibility():
    z = torch.full((5,), 3.)
    allowed = unblocked(z, torch.tensor([2., 2., 2., 3., 0.]),
                        torch.tensor([1., .1, 1., 1., 0.]),
                        torch.tensor([.01, .01, .3, .01, 0.]),
                        torch.tensor([.99, .99, .99, .2, .7]))
    assert allowed.tolist() == [False, True, True, False, True]


def test_rgb_requires_independent_views_and_a_majority():
    idx = np.repeat(np.arange(6), [1,2,2,3,4,2])
    frames = np.array([0, 1,1, 1,2, 1,2,3, 1,2,3,4, 1,2])
    colors = np.array([10, 10,10, 0,255, 10,20,255, 20,20,80,80, 255,240], np.uint8)
    rgb = np.column_stack((colors, np.full_like(colors, 2), np.full_like(colors, 3)))
    keep, packed = consensus(idx, frames, rgb, np.arange(len(idx),0,-1,dtype=np.float32))
    assert np.flatnonzero(keep).tolist() == [6,13]
    assert packed[keep].tolist() == [0xff140203,0xfff00203]


def test_free_space_veto_requires_a_concentrated_surface():
    args = (torch.tensor([2.,2.]), torch.tensor([4.,4.]), torch.ones(2),
            torch.tensor([.02,.35]), torch.ones(2))
    assert unblocked(*args).tolist() == [True, True]
    assert unblocked(*args, reject_free_space=True).tolist() == [False, True]
