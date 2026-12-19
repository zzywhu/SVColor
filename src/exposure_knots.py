"""Fixed LiDAR trajectory interpolation and the SO(3) left Jacobian."""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def left_jacobian(v):
    theta = np.linalg.norm(v, axis=1)[:, None, None]
    cross = np.cross(v[:, None, :], np.eye(3)).swapaxes(1, 2)
    a = 0.5 * np.sinc(theta / (2 * np.pi)) ** 2
    b = np.full_like(theta, 1 / 6)
    np.divide(theta - np.sin(theta), theta**3, out=b, where=theta > 1.0e-4)
    return np.eye(3) + a * cross + b * (cross @ cross)


class ExposureKnots:
    def __init__(self, times, exposures):
        self.times = np.asarray(times)
        self.exposures = np.asarray(exposures)
        self.right = np.searchsorted(times, exposures).clip(1, len(times) - 1)
        self.left = self.right - 1
        self.w = ((exposures - times[self.left]) / (times[self.right] - times[self.left])).clip(0, 1)

    def sample(self, poses):
        return interpolate(self.times, poses, self.exposures)


def interpolate(times, poses, queries):
    t = times - times[0]
    q = np.clip(queries - times[0], 0, t[-1])
    result = np.repeat(np.eye(4)[None], len(q), axis=0)
    result[:, :3, :3] = Slerp(t, Rotation.from_matrix(poses[:, :3, :3]))(q).as_matrix()
    result[:, :3, 3] = np.stack([np.interp(q, t, d) for d in poses[:, :3, 3].T], axis=1)
    return result
