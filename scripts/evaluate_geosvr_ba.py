"""Compatibility entry for src.geosvr_evaluation."""
from pathlib import Path
import sys

# Append: native GeoSVR/CUDA imports must retain precedence in worker processes.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))
from src.geosvr_evaluation import main


if __name__ == '__main__':
    main()
