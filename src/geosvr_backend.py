"""Locate the pinned GeoSVR model and its CUDA extension, kept outside Git."""
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = Path(os.environ.get("SVBA_GEOSVR", ROOT / "third_party/GeoSVR")).expanduser().resolve()
PINNED_COMMIT = "44bf7e74471e4cbeb2a11a7f86870208a2861bd1"
default_python = Path.home() / "anaconda3/envs/geosvr/bin/python"
GEOPYTHON = (
    Path(os.environ.get("SVBA_PYTHON", default_python if default_python.is_file() else sys.executable))
    .expanduser()
    .resolve()
)


def prepare():
    if not (UPSTREAM / "src/sparse_voxel_model.py").is_file():
        raise FileNotFoundError(
            f"Set SVBA_GEOSVR to a GeoSVR checkout at {PINNED_COMMIT} (docs/setup.md)"
        )
    version = subprocess.check_output(
        ["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True
    ).strip()
    if version != PINNED_COMMIT:
        raise RuntimeError(f"Expected GeoSVR {PINNED_COMMIT}, got {version}")
    return dict(repository="https://github.com/Fictionarry/GeoSVR", commit=version)


def worker_environment():
    env = os.environ.copy()
    cuda = env.get("CUDA_HOME", "/usr/local/cuda-11.8")
    env.update(
        PYTHONPATH=os.pathsep.join(map(str, (UPSTREAM / "cuda", UPSTREAM, ROOT))),
        CUDA_HOME=cuda,
        PATH=cuda + "/bin:" + env.get("PATH", ""),
        SVBA_GEOSVR=str(UPSTREAM),
        SVBA_PYTHON=str(GEOPYTHON),
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="1",
        PYTHONUNBUFFERED="1",
    )
    return env


def save(path, report):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(report, indent=2) + "\n")
    temp.replace(path)
