"""Resolve complete-pipeline and standalone native scene outputs uniformly."""
import json
from pathlib import Path


def scene_directory(run):
    run=Path(run).resolve()
    if (run/'pipeline.json').is_file():
        record=json.loads((run/'pipeline.json').read_text())
        return run/'sv' if (run/'sv/run.json').is_file() else Path(record.get('scene_run',run/'sv'))
    return run
