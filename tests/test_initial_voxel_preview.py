import numpy as np

from src.initial_voxel_preview import _first_faces


def test_first_allocated_face_wins_at_metric_distance():
    pose = np.eye(4)
    # Rotate the camera so the principal ray looks along world +X.
    pose[:3, :3] = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
    pose[:3, 3] = [1, 2, 3]
    boxes = np.array([[12., 2., 3.], [6., 2., 3.]])
    for centers in (boxes, boxes[::-1].copy()):
        distance, normal, _, _ = _first_faces(centers, np.array([2., 2.]), pose, 4., 4., 2., 1., 5, 7, 30.)
        assert distance[1, 2] == 4.
        np.testing.assert_array_equal(normal[1, 2], [0, 128, 128])
        assert np.isclose(distance[1, 3], np.sqrt(17))
        assert distance[4, 6] == 0
    distance, *_ = _first_faces(boxes, np.ones(2)*2, pose, 4., 4., 2., 1., 5, 7, 3.)
    assert not distance.any()


def test_camera_inside_allocated_voxel_has_visible_exit_face():
    distance, _, _, _ = _first_faces(np.zeros((1, 3)), np.ones(1)*2, np.eye(4),
                                     4., 4., 1., 1., 3, 3, 30.)
    assert distance[1, 1] == 1.
