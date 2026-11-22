import numpy as np

from src.dataloader.lidar_rays import LidarRays
from src.dataloader import reader_easycolor
from src.lidar_surface import training_surface_observations


def test_confidence_requires_agreement_between_training_scans(tmp_path, monkeypatch):
    rows = np.zeros((3, 8))
    rows[:, 0], rows[:, -1] = np.arange(3), 1
    np.savetxt(tmp_path / 'lidar_poses.txt', rows)
    x, y = np.meshgrid(np.linspace(-.6, .6, 32), np.linspace(-.6, .6, 32))
    plane = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, 2.))).astype(np.float32)
    paths = ('0.pcd', '1.pcd', '2.pcd')
    changed = set()
    accessed = []

    def read(path):
        assert path.name in paths
        accessed.append(path.name)
        points = plane.copy()
        if path.name in changed:
            points[:, 2] += .06
        return points

    monkeypatch.setattr(reader_easycolor, 'read_xyz', read)
    rays = LidarRays(np.zeros((3, 3), np.float32), np.tile([0., 0., 1.], (3, 1)).astype(np.float32),
                     np.full(3, 2., np.float32), paths, 0., np.arange(3.), np.arange(3))
    meta = dict(source=str(tmp_path), preparation=dict(tolerance=.15))
    normal, valid = training_surface_observations(meta, rays)
    assert valid.all()
    np.testing.assert_allclose(np.abs(normal[:, 2]), 1, atol=1e-6)
    changed.add('1.pcd')
    _, valid = training_surface_observations(meta, rays)
    assert not valid.any()
    assert set(accessed) == set(paths)
