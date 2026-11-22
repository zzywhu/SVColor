import numpy as np
from scipy.spatial.transform import Rotation

from src.trajectory_time_pose import FixedTrajectory, ExtrinsicTimePoses
from src.pose_solver import solve_pose_system


def make_model():
    trajectory = np.repeat(np.eye(4)[None], 5, axis=0)
    trajectory[:, :3, :3] = Rotation.from_euler('xyz',
        [[0, 0, 0], [.1, .04, .02], [.12, .08, -.06], [.2, -.04, .1], [.1, .1, .2]]).as_matrix()
    trajectory[:, :3, 3] = [[0, 0, 0], [.3, .1, 0], [.6, -.2, .2], [.7, .3, .1], [1., .4, .2]]
    extrinsic = np.eye(4)
    extrinsic[:3, :3] = Rotation.from_euler('xyz', [.2, -.3, .1]).as_matrix()
    extrinsic[:3, 3] = [.1, -.2, .4]
    body_from_lidar = np.eye(4)
    body_from_lidar[:3, :3] = Rotation.from_euler('xyz', [.1, .2, -.3]).as_matrix()
    body_from_lidar[:3, 3] = [.2, .1, -.05]
    fixed = FixedTrajectory(1000 + np.arange(5)*.5, trajectory, body_from_lidar)
    model = ExtrinsicTimePoses(fixed, [1000.3, 1000.8, 1001.2, 1002.5], extrinsic, [0, 1, 2])
    state = model.state_dict()
    state['times'][:3] += [.03, .04, -.03]
    model.load_state_dict(state)
    return model


def test_time_and_shared_extrinsic_jacobian():
    model = make_model()
    poses = model.compose(ids=model.problem_ids)
    mapping = model.tangent_map(poses)
    assert mapping.shape == (18, 9)
    eps = 1e-7
    for column in range(9):
        step = np.zeros(9); step[column] = eps
        plus, _ = model.retract_parameters(step)
        minus, _ = model.retract_parameters(-step)
        transform = plus @ np.linalg.inv(minus)
        numeric = np.column_stack((Rotation.from_matrix(transform[:, :3, :3]).as_rotvec(), transform[:, :3, 3]))/(2*eps)
        np.testing.assert_allclose(numeric.ravel(), mapping[:, column].toarray().ravel(), atol=2e-7, rtol=1e-6)


def test_trial_purity_domain_bounds_and_checkpoint():
    model = make_model()
    original = model.state_dict()
    step = model.limit_update(np.ones(9)*100)
    _, trial = model.retract_parameters(step)
    np.testing.assert_array_equal(model.state['times'], original['times'])
    model.accept(trial)
    restored = make_model(); restored.load_state_dict(model.state_dict())
    np.testing.assert_array_equal(restored.compose(), model.compose())
    # Last image is beyond the end. Its offset remains valid and can move back.
    view = model.view(np.arange(4), [3], optimize_extrinsic=False)
    assert view.limit_update([1.])[0] == 0
    assert view.limit_update([-1.])[0] == -.1
    _, trial = view.retract_parameters(view.limit_update([-1.]))
    view.accept(trial)
    assert model.state['times'][3] == model.trajectory.times[-1]-.1


def test_scalar_query_recovery_keeps_training_poses_and_extrinsic_fixed():
    model = make_model()
    model.state['times'][3] -= .2
    before = model.compose()
    extrinsic = model.state['extrinsic'].copy()
    target = model.compose(dict(extrinsic=extrinsic, times=np.array([.53, 1.04, .97, 1.88])))[3]

    class Difference:
        def evaluate(self, poses, jacobian):
            residual = (poses[3, :3, 3]-target[:3, 3])*100
            jac = np.zeros((3, 12))
            # The patch interface has two camera blocks. Query is second.
            p = poses[3, :3, 3]
            skew = np.array([[0, -p[2], p[1]], [p[2], 0, -p[0]], [-p[1], p[0], 0]])
            jac[:, 6:9] = -skew*100
            jac[:, 9:] = np.eye(3)*100
            return residual, jac, np.tile(np.r_[np.arange(6), np.arange(18,24)], (3,1))

    view = model.view(np.arange(4), [3], optimize_extrinsic=False)
    result, history = solve_pose_system(before, before, Difference(), None, 8,
        pose_rotation_sigma=100, pose_position_sigma=100, parameterization=view)
    np.testing.assert_array_equal(result[:3], before[:3])
    np.testing.assert_array_equal(extrinsic, model.state['extrinsic'])
    np.testing.assert_allclose(model.compose(), result, atol=1e-13)
    assert abs(model.state['times'][3]-1.88) < 1e-5
    assert any(h['accepted'] for h in history)
