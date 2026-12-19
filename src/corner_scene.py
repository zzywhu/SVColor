"""Trainable SVRaster corner appearance with fused CUDA ray integration."""
import ctypes
from functools import lru_cache
from pathlib import Path
import shutil
import subprocess
import tempfile

import torch
@lru_cache(maxsize=1)
def integrator():
    major, minor = torch.cuda.get_device_capability()
    source = Path(__file__).resolve().parents[1] / "cuda/src/corner_integrator.cu"
    with tempfile.TemporaryDirectory() as temp:
        library = Path(temp) / "integrator.so"
        subprocess.run(
            [
                shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc",
                "-O3",
                "--shared",
                "-Xcompiler",
                "-fPIC",
                f"-arch=sm_{major}{minor}",
                str(source),
                "-o",
                str(library),
            ],
            check=True,
        )
        lib = ctypes.CDLL(str(library))
    lib.render_corner_rays.argtypes = (
        [ctypes.c_int]
        + [ctypes.c_void_p] * 14
        + [ctypes.c_int, ctypes.c_int, ctypes.c_float]
        + [ctypes.c_void_p] * 8
    )
    lib.trace_corner_intervals.argtypes = (
        [ctypes.c_int] + [ctypes.c_void_p] * 4
        + [ctypes.c_int, ctypes.c_void_p, ctypes.c_double, ctypes.c_double]
        + [ctypes.c_void_p] * 6
    )
    lib.corner_tile_count.argtypes = [ctypes.c_int] * 2
    lib.project_corner_tiles.argtypes = (
        [ctypes.c_int] * 3 + [ctypes.c_float] * 4 + [ctypes.c_void_p] * 4
        + [ctypes.c_float] * 2 + [ctypes.c_void_p] * 4
    )
    lib.corner_tile_sort_bytes.argtypes = [ctypes.c_int] * 2
    lib.corner_tile_sort_bytes.restype = ctypes.c_size_t
    lib.bin_corner_tiles.argtypes = (
        [ctypes.c_int] * 4 + [ctypes.c_void_p] * 11 + [ctypes.c_size_t, ctypes.c_void_p]
    )
    lib.trace_corner_tiles.argtypes = (
        [ctypes.c_int] * 3 + [ctypes.c_void_p] * 8 + [ctypes.c_double] + [ctypes.c_void_p] * 6
    )
    return lib


def _trace_device(trace, args, origin):
    n = len(origin)
    stream = torch.cuda.current_stream(origin.device).cuda_stream
    counts = torch.empty(n, dtype=torch.int64, device=origin.device)
    error = trace(*args, counts.data_ptr(), None, None, None, None, stream)
    if error:
        raise RuntimeError(f"CUDA interval count failed with error {error}")
    offsets = counts.new_zeros(n + 1)
    torch.cumsum(counts, dim=0, out=offsets[1:])
    count = int(offsets[-1])
    leaves = torch.empty(count, dtype=torch.int32, device=origin.device)
    entry = torch.empty(count, dtype=torch.float32, device=origin.device)
    exit = torch.empty_like(entry)
    if count:
        error = trace(*args, None, offsets.data_ptr(), leaves.data_ptr(),
                      entry.data_ptr(), exit.data_ptr(), stream)
        if error:
            raise RuntimeError(f"CUDA interval write failed with error {error}")
    return offsets, leaves, entry, exit


def trace_cuda(field, origin, direction, near=None):
    # The CUDA interface reads packed XYZ triples through raw pointers.
    origin, direction = origin.contiguous(), direction.contiguous()
    if near is not None:
        near = near.contiguous()
    tree, root_min = field.cuda_octree
    return _trace_device(integrator().trace_corner_intervals, (
        len(origin), origin.data_ptr(), direction.data_ptr(), tree.data_ptr(),
        near.data_ptr() if near is not None else None, field.max_level,
        root_min.data_ptr(), field.extent, field.far,
    ), origin)


def ray_intervals(field, origins, directions):
    """Detached CUDA ray traversal for differentiable sparse integration."""
    device = field.keys.device
    origin = torch.as_tensor(origins, dtype=torch.float64, device=device)
    direction = torch.as_tensor(directions, dtype=torch.float64, device=device)
    offsets, leaves, _, _ = trace_cuda(field, origin, direction)
    row = torch.arange(len(origin), device=device).repeat_interleave(offsets.diff(), output_size=len(leaves))
    return offsets, row, leaves.long()
