import json

import cv2
import numpy as np
import pytest
import yaml

from src.dataloader.pose_inputs import camera_table, initial_camera_file, write_camera_table
from src.dataloader.reader_easycolor import calibration_parameters, capture_metadata, manifest_image
from src.easycolor_calibration import calibration_path
from src.geosvr_input import export
from src.easycolor_calibration import capture_root


def test_sequence_selects_calibration_and_unknown_requires_override(tmp_path):
    for name, group in (("CBD_Building_01", 1), ("Retail_Street", 1), ("Main_Building", 2),
                        ("CBD_Building_03", 2), ("HKU_Cultural_Center_01", 2)):
        capture=capture_root("fastlivo2",None)
        assert capture.name == "fastlivo2"
        assert calibration_path(capture/name).name == f"easycolor_livo2_{group}.yaml"
    unknown = tmp_path / "fastlivo2" / "new_sequence"
    with pytest.raises(ValueError, match="supply --calibration"):
        calibration_path(unknown)
    custom = tmp_path / "custom.yaml"
    assert calibration_path(unknown, custom) == custom
    assert calibration_path(tmp_path/"Campus_obj").name == "easycolor_r3lio_calibration.yaml"


def test_raw_and_rectified_inputs_share_one_pinhole_projection(tmp_path):
    source = tmp_path / "fastlivo2" / "Retail_Street"
    raw, undist = source / "all_image_back", source / "all_image_undist"
    raw.mkdir(parents=True)
    undist.mkdir()
    calib = calibration_path(source)
    k, d, camera_from_body = calibration_parameters(yaml.safe_load(calib.read_text()))
    np.testing.assert_allclose(k[:2, [0, 1, 2]], [[646.78472, 0, 313.456795], [0, 646.65775, 261.399612]])
    maps = cv2.initUndistortRectifyMap(k.astype("float32"), d.astype("float32"), np.eye(3),
                                       k.astype("float32"), (640, 512), cv2.CV_16SC2)
    image = np.random.default_rng(4).integers(0, 256, (512, 640, 3), dtype=np.uint8)
    rectified = cv2.remap(image, *maps, cv2.INTER_LINEAR)
    for stamp in (1, 2, 3):
        assert cv2.imwrite(str(raw / f"{stamp}.png"), image)
    assert cv2.imwrite(str(undist / "1.png"), rectified)
    np.savetxt(source / "lidar_poses.txt", [[t, t, 0, 0, 0, 0, 0, 1] for t in (1, 2, 3)])
    derived = initial_camera_file(source, calib, None, tmp_path)
    m = capture_metadata(source, calib, camera_pose_path=derived)
    poses = camera_table(derived, m["frames"])
    body_from_world = np.eye(4)
    body_from_world[0, 3] = -2
    np.testing.assert_allclose(poses[1], camera_from_body @ body_from_world, atol=1e-8)
    assert derived.parent == tmp_path and not (source / "pose").exists()

    # A supplied pose table can cover a subset and have a different pose from LiDAR.
    db_pose = source / "pose" / "pose_init.txt"
    db_pose.parent.mkdir()
    write_camera_table(db_pose, [dict(timestamp=t, w2c=np.eye(4)) for t in (1, 3)])
    assert initial_camera_file(source, calib, None, tmp_path) != db_pose
    assert len(np.loadtxt(derived, ndmin=2)) == 3
    m = capture_metadata(source, calib)
    assert [frame["timestamp"] for frame in m["frames"]] == [1, 3]
    assert not m["frames"][0].get("rectify") and m["frames"][1]["rectify"]
    out = tmp_path / "export"
    export(source, calib, db_pose, out)
    exported = json.loads((out / "easycolor_manifest.json").read_text())
    for i in range(2):
        np.testing.assert_array_equal(manifest_image(m, i), rectified)
        np.testing.assert_array_equal(manifest_image(exported, i), rectified)
    assert (out / "images" / "1.png").is_symlink()
    assert not (out / "images" / "3.png").is_symlink()
    (raw / "1.png").unlink()
    remaining = capture_metadata(source, calib)
    assert [frame['timestamp'] for frame in remaining['frames']] == [3.]
    assert len(camera_table(db_pose, remaining['frames'])) == 1
