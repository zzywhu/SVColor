"""Render and evaluate a trained native GeoSVR SVColor run at saved final poses."""
import argparse
from pathlib import Path

from src.geosvr_training import main as train_main


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    train_main(['--evaluate-only', str(args.run)], formal=True)


if __name__ == '__main__':
    main()
