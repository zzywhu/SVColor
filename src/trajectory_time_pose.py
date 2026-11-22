"""Camera poses from a fixed LiDAR trajectory, shared extrinsic and image times.

Only camera queries change. The physical trajectory, range rays and map points
are never modified. All time derivatives are analytic (linear position/SLERP).
"""
import copy

import numpy as np
from scipy.sparse import coo_matrix
from scipy.spatial.transform import Rotation

from src.pose_parameterization import adjoint


class FixedTrajectory:
    def __init__(self, times, world_from_body, body_from_lidar=None):
        times = np.asarray(times, dtype=float)
        self.epoch = float(times[0])
        self.times = times - self.epoch  # Avoid large Unix times in optimization.
        self.poses = np.asarray(world_from_body, dtype=float)
        if len(times) < 2 or np.any(np.diff(times) <= 0) or self.poses.shape != (len(times), 4, 4):
            raise ValueError('Expected an ordered trajectory with at least two poses')
        if not np.isfinite(self.poses).all() or not np.isfinite(times).all():
            raise ValueError('Nonfinite trajectory')
        self.body_from_lidar = np.eye(4) if body_from_lidar is None else np.asarray(body_from_lidar)
        self.dt = np.diff(self.times)
        self.angular = Rotation.from_matrix(
            self.poses[:-1, :3, :3].transpose(0, 2, 1) @ self.poses[1:, :3, :3]
        ).as_rotvec() / self.dt[:, None]
        self.velocity = np.diff(self.poses[:, :3, 3], axis=0) / self.dt[:, None]

    def sample(self, relative_times):
        q = np.asarray(relative_times, dtype=float)
        if np.any(q < self.times[0] - 1e-10) or np.any(q > self.times[-1] + 1e-10):
            raise ValueError('Camera query outside the fixed LiDAR trajectory')
        q = np.clip(q, self.times[0], self.times[-1])
        index = np.searchsorted(self.times, q, side='right').clip(1, len(self.times)-1) - 1
        elapsed = q - self.times[index]
        result = self.poses[index].copy()
        result[:, :3, :3] = result[:, :3, :3] @ Rotation.from_rotvec(
            self.angular[index] * elapsed[:, None]).as_matrix()
        result[:, :3, 3] += self.velocity[index] * elapsed[:, None]
        body_twist = np.column_stack((self.angular[index],
            np.einsum('nji,nj->ni', result[:, :3, :3], self.velocity[index])))
        return result @ self.body_from_lidar, body_twist


class ExtrinsicTimePoses:
    """Rectangular camera tangent map: dc_i = de + time_tangent_i * dt_i.

    Every offset is independent. No auxiliary six-DoF poses, smoothing or extra
    clock prior is used. Existing camera priors and LM damping remain in force.
    Extrinsic/time may be ambiguous under constant-twist motion; the resulting
    camera poses, rather than the decomposition, are the experiment's output.
    """
    def __init__(self, trajectory, image_times, initial_extrinsic, problem_ids=None,
                 max_time_shift=1., max_time_step=.1):
        if max_time_shift <= 0 or max_time_step <= 0:
            raise ValueError('Time bounds and step must be positive')
        self.trajectory = trajectory
        self.image_times = np.asarray(image_times, dtype=float)
        self.relative_images = self.image_times - trajectory.epoch
        right = np.searchsorted(trajectory.times, self.relative_images).clip(0, len(trajectory.times)-1)
        left = (right-1).clip(0)
        nearest = np.where(abs(trajectory.times[left]-self.relative_images) <
                           abs(trajectory.times[right]-self.relative_images), left, right)
        self.initial_query_times = trajectory.times[nearest].copy()
        self.lower = np.maximum(trajectory.times[0], self.initial_query_times-max_time_shift)
        self.upper = np.minimum(trajectory.times[-1], self.initial_query_times+max_time_shift)
        self.initial_extrinsic = np.asarray(initial_extrinsic, dtype=float).copy()
        self.state = dict(extrinsic=self.initial_extrinsic.copy(), times=self.initial_query_times.copy())
        self.max_time_shift = float(max_time_shift)
        self.max_time_step = float(max_time_step)
        ids = np.arange(len(image_times)) if problem_ids is None else np.asarray(problem_ids, dtype=int)
        self.problem_ids = ids
        self.active_ids = ids.copy()
        self.optimize_extrinsic = True

    def view(self, problem_ids, active_ids, *, optimize_extrinsic=False):
        """A solve view sharing state, e.g. scalar-only heldout localization."""
        result = copy.copy(self)
        result.problem_ids = np.asarray(problem_ids, dtype=int)
        result.active_ids = np.asarray(active_ids, dtype=int)
        result.optimize_extrinsic = optimize_extrinsic
        if len(np.unique(result.active_ids)) != len(result.active_ids) or not np.isin(result.active_ids, result.problem_ids).all():
            raise ValueError('Active time variables must be distinct problem cameras')
        return result

    def compose(self, state=None, ids=None):
        state = self.state if state is None else state
        ids = np.arange(len(self.image_times)) if ids is None else np.asarray(ids)
        world_from_lidar, _ = self.trajectory.sample(state['times'][ids])
        return state['extrinsic'] @ np.linalg.inv(world_from_lidar)

    def tangent_map(self, poses):
        expected = self.compose(ids=self.problem_ids)
        if not np.allclose(poses, expected, atol=1e-8, rtol=0):
            raise ValueError('Time-parameter state and camera table disagree')
        _, twist = self.trajectory.sample(self.state['times'][self.problem_ids])
        camera_twist = -twist @ adjoint(self.state['extrinsic'] @
            np.linalg.inv(self.trajectory.body_from_lidar)).T
        rows, cols, values = [], [], []
        count = len(self.problem_ids)
        if self.optimize_extrinsic:
            rows.extend(range(count*6)); cols.extend(np.tile(np.arange(6), count)); values.extend(np.ones(count*6))
        slots = {int(frame): slot for slot, frame in enumerate(self.active_ids)}
        start = 6 if self.optimize_extrinsic else 0
        for i, frame in enumerate(self.problem_ids):
            if int(frame) in slots:
                rows.extend(6*i+np.arange(6)); cols.extend([start+slots[int(frame)]]*6); values.extend(camera_twist[i])
        return coo_matrix((values, (rows, cols)), shape=(count*6, start+len(slots))).tocsr()

    def limit_update(self, update):
        update = np.asarray(update).copy()
        start = 6 if self.optimize_extrinsic else 0
        current = self.state['times'][self.active_ids]
        update[start:] = np.clip(update[start:],
            np.maximum(-self.max_time_step, self.lower[self.active_ids]-current),
            np.minimum(self.max_time_step, self.upper[self.active_ids]-current))
        return update

    def retract_parameters(self, update):
        from src.pose_solver import left_increment
        start = 6 if self.optimize_extrinsic else 0
        extrinsic = left_increment(self.state['extrinsic'], update[:6]) if start else self.state['extrinsic'].copy()
        times = self.state['times'].copy()
        times[self.active_ids] += update[start:]
        # Floating-point tolerance only; actual bounds were enforced in limit_update.
        if np.any(times < self.lower-1e-9) or np.any(times > self.upper+1e-9):
            raise ValueError('Time step escaped its association bounds')
        times = np.clip(times, self.lower, self.upper)
        trial = dict(extrinsic=extrinsic, times=times)
        return self.compose(trial, self.problem_ids), trial

    def accept(self, trial):
        self.state.update(extrinsic=trial['extrinsic'].copy(), times=trial['times'].copy())

    def state_dict(self):
        return dict(extrinsic=self.state['extrinsic'].copy(), times=self.state['times'].copy())

    def load_state_dict(self, state):
        e, times = np.asarray(state['extrinsic']), np.asarray(state['times'])
        if (e.shape != (4, 4) or times.shape != self.initial_query_times.shape or
            not np.isfinite(e).all() or not np.isfinite(times).all() or
            np.any(times < self.lower-1e-9) or np.any(times > self.upper+1e-9)):
            raise ValueError('Invalid extrinsic/time checkpoint')
        self.accept(dict(extrinsic=e, times=times))
