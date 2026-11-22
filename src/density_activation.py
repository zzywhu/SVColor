"""Numerically safe counterpart of SVRaster's piecewise CUDA density activation."""
import torch


def exp_linear_11(x):
    # torch.where evaluates both branches. Without this clamp, the unused exp
    # overflows for large positive densities and its backward computes 0*inf.
    exponential = torch.exp(.909090909091*x.clamp_max(1.1)-.904689820196)
    return torch.where(x>1.1,x,exponential)
