import numpy as np
import pytest
from src.oxford_spires import (
    BASE_FROM_LIDAR,
    camera_matches,
    local_xyz,
    rectification,
    select_capture,
)
from src.easycolor_calibration import calibration_path, capture_root


def test_base_frame_cloud_and_pose_preserve_world_coordinates():
    body = np.array([[3, 2, 1, 0], [-1, 0, 5, 0]], "<f4")
    header = b"FIELDS x y z rgb\nSIZE 4 4 4 4\nTYPE F F F U\nCOUNT 1 1 1 1\nPOINTS 2\nDATA binary\n"
    lidar = local_xyz(header + body.tobytes())
    world = np.eye(4)
    world[:3, 3] = [4, -8, 2]
    np.testing.assert_allclose(
        (world @ BASE_FROM_LIDAR @ np.c_[lidar, np.ones(2)].T).T[:, :3],
        body[:, :3] + world[:3, 3],
        atol=1e-6,
    )


def test_image_matching_uses_exposure_time_and_rejects_missing_frames():
    files = ["cam0/100.020.jpg", "cam0/100.302.jpg", "cam1/100.000.jpg"]
    names, ts, err = camera_matches(np.array([100.0, 100.3]), files, "cam0")
    assert names == files[:2]
    np.testing.assert_allclose(ts, [100.02, 100.302])
    assert max(err) < 0.025
    with pytest.raises(ValueError):
        camera_matches(np.array([100.0, 101.0]), files, "cam0")
    with pytest.raises(ValueError):
        camera_matches(np.array([100.0, 100.01]), files, "cam0")


def test_spires_undistorted_domain_has_no_invalid_pixels():
    intr = dict(
        distortion_model="equidistant",
        image_width=144,
        image_height=108,
        camera_matrix=dict(data=[70, 0, 71, 0, 70, 56, 0, 0, 1]),
        distortion_coefficients=dict(data=[-0.041, -0.002, 0.0034, -0.00185]),
    )
    k, (x, y) = rectification(intr)
    assert x.shape == y.shape == (108, 144)
    assert x.min() >= 0 and y.min() >= 0 and x.max() < 143 and y.max() < 107
    assert k[0, 0] > 0 and k[1, 1] > 0


def test_spires_sampling_preserves_scans_and_endpoints(tmp_path):
    src = tmp_path / "sequence"
    (src / "all_image").mkdir(parents=True)
    (src / "all_pcd_body").mkdir()
    (src / "pose").mkdir()
    for name in ["calibration.yaml", "oxford_spires.json", "lidar_poses.txt"]:
        (src / name).touch()
    for i in range(26):
        (src / "all_image" / f"{100+i}.123.png").touch()
    assert capture_root("OxfordSpires", None).name == "OxfordSpires"
    assert calibration_path(src) == src / "calibration.yaml"
    assert select_capture(src, tmp_path / "out", 1) == src
    sampled = select_capture(src, tmp_path / "out", 3)
    assert (sampled / "pose").samefile(src / "pose")
    assert (sampled / "all_pcd_body").samefile(src / "all_pcd_body")
    assert sorted(p.name for p in (sampled / "all_image").iterdir()) == [
        f"{100+i}.123.png" for i in [*range(0, 26, 3), 25]
    ]
