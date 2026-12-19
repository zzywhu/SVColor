"""CUDA visibility of a measured point through the final sparse density field."""
import ctypes
from functools import lru_cache
from pathlib import Path
import shutil
import subprocess
import tempfile

import torch


@lru_cache(maxsize=1)
def build():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "visibility.so"
        arch = "".join(map(str, torch.cuda.get_device_capability()))
        subprocess.run(
            [
                shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc",
                "-arch=sm_" + arch,
                "-O3",
                "--shared",
                "-Xcompiler",
                "-fPIC",
                str(
                    Path(__file__).resolve().parents[1]
                    / "cuda/src/return_visibility.cu"
                ),
                "-o",
                path,
            ],
            check=True,
        )
        lib = ctypes.CDLL(str(path))
    f = lib.visibility
    f.argtypes = (
        [ctypes.c_int]
        + [ctypes.c_void_p] * 12
        + [ctypes.c_float]
        + [ctypes.c_void_p] * 2
    )
    return f


def integrate(f, g, o, d, r, b):
    from src.corner_scene import trace_cuda
    from svraster_cuda.meta import STEP_SZ_SCALE

    if not len(r):
        return r.new_empty((0, 2))
    out = r.new_empty((len(r), 2))
    iv = trace_cuda(g, o, d)
    inputs = (*iv, o, d, r, b, g.minimum, g.size, g.keys, g.model._geo_grid_pts)
    types = (
        torch.int64,
        torch.int32,
        torch.float32,
        torch.float32,
        torch.float64,
        torch.float64,
        torch.float32,
        torch.float32,
        torch.float32,
        torch.float32,
        torch.int64,
        torch.float32,
    )
    if not all(
        t.is_contiguous() and t.dtype == dtype and t.device == r.device
        for t, dtype in zip(inputs, types)
    ):
        raise TypeError("Unexpected CUDA layout for return visibility")
    if f(
        len(r),
        *[t.data_ptr() for t in inputs],
        STEP_SZ_SCALE,
        out.data_ptr(),
        torch.cuda.current_stream().cuda_stream,
    ):
        raise RuntimeError("CUDA integration failed")
    return out
