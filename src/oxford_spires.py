"""Convert VILENS base-frame keyframes and synchronized Oxford Spires fisheye photos."""
import argparse
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from src.exposure_knots import interpolate
from src.dataloader.pose_inputs import write_camera_table
from src.dataloader.reader_easycolor import associate, read_trajectory, timestamp_files
from src.easycolor_calibration import capture_root

SEQUENCE = "2024-03-12-keble-college-02"
# Published T_base_lidar (translation [0,0,.124], quaternion xyzw [0,0,1,0]).
BASE_FROM_LIDAR = np.diag([-1.0, -1.0, 1.0, 1.0])
BASE_FROM_LIDAR[2, 3] = 0.124


def rectification(intrinsics):
    if intrinsics["distortion_model"] != "equidistant":
        raise ValueError("Expected Oxford Spires equidistant fisheye calibration")
    size = (intrinsics["image_width"], intrinsics["image_height"])
    k = np.array(intrinsics["camera_matrix"]["data"], float).reshape(3, 3)
    d = np.array(intrinsics["distortion_coefficients"]["data"], float).reshape(4)
    pin = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
        k, d, size, np.eye(3), balance=0.0
    )
    # Keep the native raster and zoom only enough to keep all output pixels valid.
    for _ in range(50):
        x, y = cv2.fisheye.initUndistortRectifyMap(
            k, d, np.eye(3), pin, size, cv2.CV_32FC1
        )
        if (
            x.min() >= 0
            and y.min() >= 0
            and x.max() < size[0] - 1
            and y.max() < size[1] - 1
        ):
            return pin, (x, y)
        pin[0, 0] *= 1.01
        pin[1, 1] *= 1.01
    raise ValueError("Could not find an all-valid pinhole domain")


def camera_matches(times, names, camera):
    images = sorted(
        n for n in names if re.fullmatch(rf"{camera}/[0-9]+\.[0-9]+\.jpg", n)
    )
    if not images:
        raise ValueError(f"Missing {camera} images")
    stamps = np.array([float(Path(n).stem) for n in images])
    ids, errors, _ = associate(times, stamps, 0.025)
    if np.any(np.diff(ids) <= 0):
        raise ValueError("Expected a unique image for each scan")
    return [images[i] for i in ids], stamps[ids], errors


def local_xyz(pcd):
    # The VIEWPOINT header describes the trajectory. Do not transform local points twice.
    header, sep, data = pcd.partition(b"DATA binary\n")
    if not sep:
        raise ValueError("Expected binary VILENS PCD")
    spec = {
        line.split()[0]: line.split()[1:]
        for line in header.decode("ascii").splitlines()
        if line.strip()
    }
    fields = spec["FIELDS"]
    if (
        fields[:3] != ["x", "y", "z"]
        or spec["TYPE"][:3] != ["F"] * 3
        or spec["SIZE"] != ["4"] * len(fields)
        or spec["COUNT"] != ["1"] * len(fields)
    ):
        raise ValueError("Unexpected VILENS PCD layout")
    xyz = np.frombuffer(data, "<f4").reshape(int(spec["POINTS"][0]), len(fields))[:, :3]
    xyz = xyz[np.isfinite(xyz).all(1)]
    if not len(xyz):
        raise ValueError("No finite points")
    return ((xyz - BASE_FROM_LIDAR[:3, 3]) @ BASE_FROM_LIDAR[:3, :3]).astype("f")


def select_capture(capture, out, stride):
    """Thin only the image timeline, preserving all local scans and native pixels."""
    if stride < 1:
        raise ValueError("Image stride must be positive")
    if not (capture / "oxford_spires.json").is_file():
        raise FileNotFoundError(f"Unprepared Oxford Spires capture: {capture}")
    frames = timestamp_files(capture / "all_image", {".png"})
    selected = frames[::stride]
    if selected[-1] != frames[-1]:
        selected.append(frames[-1])
    if len(selected) < 9:
        raise ValueError("Increase the number of Oxford Spires camera views")
    if stride == 1:
        return capture
    target = out / "capture" / "OxfordSpires" / capture.name
    photos = target / "all_image"
    photos.mkdir(parents=True, exist_ok=True)
    for name in (
        "all_pcd_body",
        "pose",
        "lidar_poses.txt",
        "calibration.yaml",
        "oxford_spires.json",
    ):
        link = target / name
        if not link.exists():
            link.symlink_to((capture / name).resolve(strict=True))
        if not link.samefile(capture / name):
            raise ValueError("Oxford Spires capture differs from the existing run")
    for _, frame in selected:
        link = photos / frame.name
        if not link.exists():
            link.symlink_to(frame)
    if timestamp_files(photos, {".png"}) != selected:
        raise ValueError("Image selection differs from the existing run")
    print(
        f"[Oxford Spires] {len(selected)}/{len(frames)} native photos, stride {stride}, all scans",
        flush=True,
    )
    return target


def prepare(root, sequence=SEQUENCE, camera="cam0"):
    if not re.fullmatch(r"2024-03-\d\d-[a-z0-9-]+", sequence):
        raise ValueError("This calibration profile is for March 2024 sequences")
    raw = root / "downloads" / "sequences" / sequence
    calib = root / "downloads/calibration"
    output = root / (sequence if camera == "cam0" else sequence + "-" + camera)
    if output.exists():
        raise FileExistsError(output)
    intr = yaml.safe_load((calib / (camera + ".yaml")).read_text())
    cam_lidar = np.array(
        yaml.safe_load((calib / "cam-lidar-imu.yaml").read_text())[camera][
            "T_cam_lidar"
        ]
    )
    pin, maps = rectification(intr)
    h, w = maps[0].shape
    calibration = dict(
        capture_family="oxford_spires",
        cam_model=dict(
            cam_width=w,
            cam_height=h,
            scale=1,
            cam_fx=float(pin[0, 0]),
            cam_fy=float(pin[1, 1]),
            cam_cx=float(pin[0, 2]),
            cam_cy=float(pin[1, 2]),
        ),
        extrin_calib=dict(
            extrinsic_T=[0, 0, 0],
            extrinsic_R=np.eye(3).flatten().tolist(),
            Rcl=cam_lidar[:3, :3].flatten().tolist(),
            Pcl=cam_lidar[:3, 3].tolist(),
        ),
    )
    times, base = read_trajectory(raw / "processed/trajectory/vilens-slam-tum.txt")
    lidar = base @ BASE_FROM_LIDAR
    with ZipFile(raw / "raw/images.zip") as images, ZipFile(
        raw / "processed/vilens-slam/undist-clouds.zip"
    ) as scans, TemporaryDirectory(dir=root) as tmp:
        work = Path(tmp) / "capture"
        for name in ["all_image", "all_pcd_body", "pose"]:
            (work / name).mkdir(parents=True)
        (work / "calibration.yaml").write_text(yaml.safe_dump(calibration))
        clouds = sorted(
            n
            for n in scans.namelist()
            if re.fullmatch(r"undist-clouds/cloud_\d+_\d{9}\.pcd", n)
        )
        stamps = [Path(n).stem[6:].replace("_", ".") for n in clouds]
        np.testing.assert_allclose(np.array(stamps, float), times, atol=1.0e-6, rtol=0)
        names, exposures, errors = camera_matches(times, images.namelist(), camera)
        world_camera = interpolate(times, lidar, exposures) @ np.linalg.inv(cam_lidar)
        write_camera_table(
            work / "pose/pose_init.txt",
            [
                dict(timestamp=t, w2c=p)
                for t, p in zip(exposures, np.linalg.inv(world_camera))
            ],
        )
        np.savetxt(
            work / "lidar_poses.txt",
            np.column_stack(
                (
                    times,
                    lidar[:, :3, 3],
                    Rotation.from_matrix(lidar[:, :3, :3]).as_quat(),
                )
            ),
            fmt="%.12f",
        )
        count = 0
        for i, (name, cloud, stamp) in enumerate(zip(names, clouds, stamps)):
            rgb = cv2.imdecode(
                np.frombuffer(images.read(name), np.uint8), cv2.IMREAD_COLOR
            )
            if rgb is None or rgb.shape[:2] != (h, w):
                raise ValueError(name)
            undist = cv2.remap(rgb, *maps, cv2.INTER_LINEAR)
            if not cv2.imwrite(
                str(work / "all_image" / (Path(name).stem + ".png")),
                undist,
                [cv2.IMWRITE_PNG_COMPRESSION, 1],
            ):
                raise IOError(name)
            xyz = local_xyz(scans.read(cloud))
            np.save(work / "all_pcd_body" / (stamp + ".npy"), xyz)
            count += len(xyz)
            if i % 100 == 0:
                print(i + 1, len(clouds), name, flush=True)
        info = dict(
            sequence=sequence,
            camera=camera,
            scans=len(clouds),
            images=len(names),
            points=count,
            max_offset_ms=float(errors.max() * 1000),
            resolution=[w, h],
            trajectory="VILENS world_from_base @ base_from_lidar",
            source="https://huggingface.co/datasets/ori-drs/oxford_spires_dataset",
            license="CC BY-NC-SA 4.0",
        )
        (work / "oxford_spires.json").write_text(json.dumps(info, indent=2) + "\n")
        work.rename(output)
        print(output, info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=capture_root("OxfordSpires", None))
    parser.add_argument("--sequence", default=SEQUENCE)
    parser.add_argument("--camera", choices=("cam0", "cam1", "cam2"), default="cam0")
    args = parser.parse_args()
    cv2.setNumThreads(3)
    prepare(args.root, args.sequence, args.camera)
