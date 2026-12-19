import csv
from pathlib import Path

import numpy as np

from src import colored_cloud
from src.dataloader.pose_inputs import split_frame_indices


def test_color_sources_and_scored_views_follow_camera_split(tmp_path, monkeypatch):
    width = height = 12
    frames = [{"timestamp": float(i), "image": f"{i}.png"} for i in range(5)]
    meta = {
        "frames": frames,
        "image_size": [width, height],
        "intrinsics": np.eye(3).tolist(),
        "distortion": [0.0] * 4,
        "source": str(tmp_path),
    }
    train_ids, test_ids = split_frame_indices(len(frames), 3)
    scans = [(frame["timestamp"], Path(frame["image"])) for frame in frames]
    transforms = np.repeat(np.eye(4)[None], len(frames), axis=0)
    monkeypatch.setattr(colored_cloud, "timestamp_files", lambda *_: scans)
    monkeypatch.setattr(colored_cloud, "read_trajectory", lambda _: (np.array([t for t, _ in scans]), transforms))
    monkeypatch.setattr(
        colored_cloud, "read_xyz", lambda _: np.array([[0, 0, 1]], np.float32)
    )
    images_read = []

    def read_image(_, index):
        images_read.append(index)
        return np.full((height, width, 3), 10 * index + 1, dtype=np.uint8)

    monkeypatch.setattr(colored_cloud, "read_image", read_image)

    initial = transforms.copy()
    initial[test_ids, 0, 3] = [0, 3]
    final = initial.copy()
    final[test_ids, 0, 3] += 10
    renders = []

    class Renderer:
        def __init__(self, *_):
            pass

        def render(self, name, matrix, first, last):
            renders.append((name, matrix[3], first, last))
            return np.zeros((height, width, 3), np.uint8), np.ones(
                (height, width), bool
            )

    monkeypatch.setattr(colored_cloud, "CloudRenderer", Renderer)
    summary = colored_cloud.evaluate_pose_pair(
        tmp_path, meta, initial, final, train_ids=train_ids, test_ids=test_ids
    )
    cloud = colored_cloud.read_cloud(tmp_path / "colored_cloud.pcd")
    np.testing.assert_array_equal(cloud["source"], train_ids)
    np.testing.assert_array_equal(cloud["rgb"] & 255, 10 * train_ids + 1)
    with (tmp_path / "eval/per_frame.csv").open() as stream:
        scored = [int(row["frame"]) for row in csv.DictReader(stream)]
    assert images_read == [*train_ids, *test_ids]
    assert renders == [
        ("initial", 0, 0, 1),
        ("final", 0, 0, 1),
        ("initial", 3, 3, 4),
        ("final", 3, 3, 4),
    ]
    assert summary["source_exclusion_seconds"] == 0
    assert scored == test_ids.tolist()
    assert summary["evaluated_frame_indices"] == test_ids.tolist()
    assert summary["preview_frames"] == test_ids.tolist()
    assert summary["valid_frames"] == len(test_ids)


def test_cloud_coloring_uses_each_methods_lidar_and_camera_poses(tmp_path, monkeypatch):
    scans = [(0., tmp_path / '0.pcd'), (1., tmp_path / '1.pcd')]
    meta = dict(source=str(tmp_path), frames=[dict(timestamp=1.)], image_size=[10, 10],
                intrinsics=[[2., 0., 4.], [0., 2., 4.], [0., 0., 1.]], distortion=[0.] * 4)
    lidar = np.array([[0., 0., 0., 0., 0., 0., 0., 1.], [1., 0., 0., 0., 0., 0., 0., 1.]])
    np.savetxt(tmp_path / 'lidar_poses.txt', lidar)
    optimized = tmp_path / 'optimized.txt'
    # Associate the correct sample by timestamp even when trajectory rows are reordered.
    lidar[1, 1] = 1.
    np.savetxt(optimized, lidar[::-1])
    camera = np.eye(4)[None]
    updated_camera = camera.copy()
    updated_camera[0, 0, 3] = 1.
    image = np.zeros((10, 10, 3), dtype=np.uint8)
    image[4, 4, 0], image[4, 6, 0] = 41, 63
    monkeypatch.setattr(colored_cloud, 'timestamp_files', lambda *_: scans)
    monkeypatch.setattr(colored_cloud, 'read_xyz', lambda _: np.array([[0., 0., 2.]], dtype=np.float32))
    monkeypatch.setattr(colored_cloud, 'read_image', lambda *_: image)

    counts = colored_cloud.build_clouds(tmp_path, meta, {'initial': camera, 'updated': updated_camera},
                                        [0], lidar_trajectories={'updated': optimized})

    assert counts == {'initial': 1, 'updated': 1}
    initial = colored_cloud.read_cloud(tmp_path / 'initial.pcd')[0]
    updated = colored_cloud.read_cloud(tmp_path / 'updated.pcd')[0]
    np.testing.assert_array_equal(initial['xyz'], [0., 0., 2.])
    np.testing.assert_array_equal(updated['xyz'], [1., 0., 2.])
    assert initial['rgb'] & 255 == 41
    assert updated['rgb'] & 255 == 63
