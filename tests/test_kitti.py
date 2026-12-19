from pathlib import Path

import pytest
import yaml

from src.easycolor_calibration import CFG, calibration_path, capture_root
from src.dataloader.reader_easycolor import calibration_parameters

def test_kitti_uses_sequence_calibration_and_respects_override(tmp_path):
    root = capture_root('KITTI', tmp_path / 'Kitti')
    path = calibration_path(root / '07')
    assert path == CFG / 'easycolor_kitti_07.yaml'
    k, distortion, extrinsic = calibration_parameters(yaml.safe_load(path.read_text()))
    assert k[0, 2] == pytest.approx(607.1928)
    assert not distortion.any()
    assert extrinsic[2, 0] > .99  # Forward in the Velodyne frame projects forward in camera Z.
    with pytest.raises(ValueError, match='--calibration'):
        calibration_path(root / '08')
    other = Path('/tmp/test-kitti-calibration.yaml')
    assert calibration_path(root / '08', other) == other
