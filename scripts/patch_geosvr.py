"""Compatibility entry for src.geosvr_backend."""
from pathlib import Path
import sys

# Append: native GeoSVR/CUDA imports must retain precedence in worker processes.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))
from src.geosvr_backend import prepare, hooks, strip_hooks, UPSTREAM, DESTINATION


if __name__ == '__main__':
    print(prepare())
