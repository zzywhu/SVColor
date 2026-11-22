"""Migrate verified monocular priors out of an old run without training."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
from src.geosvr_cache import migrate_mono_cache


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--cache-root', type=Path, default=ROOT/'.cache')
    args = parser.parse_args()
    print(json.dumps(migrate_mono_cache(args.run, args.cache_root), indent=2))
