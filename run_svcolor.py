"""Launch fixed geometry, visual surface optimization and SH0 rendering BA."""
import os
import sys

from src.geosvr_backend import ROOT, GEOPYTHON, worker_environment


def main():
    script = ROOT / "scripts/train_density_rig.py"
    os.execve(GEOPYTHON, [str(GEOPYTHON), str(script), *sys.argv[1:]], worker_environment())


if __name__ == "__main__":
    main()
