import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from src.lookahead_pose import accept_rgb_updates,lookahead_set,verify_planned_visits
from src.pose_parameterization import ExtrinsicBodyPoses
from src.pose_solver import solve_pose_system


def test_lookahead_uses_exact_future_native_slice_including_last_polish_interval():
    order=[2,0,1,2,1,0,2,1,0,1,2,0]
    original=order.copy()
    active,counts,interval=lookahead_set(order,3,4,12,7)
    np.testing.assert_array_equal(active,[0,1,2]);np.testing.assert_array_equal(counts,[1,1,2])
    assert interval==(4,7) and order==original
    active,counts,interval=lookahead_set(order,7,4,12,7)
    assert interval==(8,12) and counts.sum()==5
    plan=dict(interval=list(interval),frames=[10,11,12],scheduled_visits=counts.tolist())
    assert verify_planned_visits(plan,[10,11,12],counts,12)['matched']
    with pytest.raises(RuntimeError,match='Actual map sampling'):
        verify_planned_visits(plan,[10,11,12],counts+1,12)


def test_rgb_rejection_keeps_old_pose_without_changing_camera_sampling():
    before=np.repeat(np.eye(4)[None],4,axis=0);candidate=before.copy();candidate[:,0,3]=.08
    final,rows=accept_rgb_updates(before,candidate,[0,2,3],[.2,.2,.2],[.1,.3,np.nan])
    np.testing.assert_array_equal(final[0],candidate[0])
    np.testing.assert_array_equal(final[1:],before[1:])
    assert [r['accepted'] for r in rows]==[True,False,False]
    json.dumps(rows,allow_nan=False)
    # Rejected camera2 remains in the next native training interval.
    assert 2 in lookahead_set([0,2,3,1],0,4,4,4)[0]


def test_active_shared_extrinsic_map_has_full_subset_rank_and_fixed_other_cameras():
    poses=np.repeat(np.eye(4)[None],5,axis=0)
    poses[:,:3,:3]=Rotation.from_euler('y',np.arange(5)*.05).as_matrix()
    poses[:,:3,3]=np.arange(15).reshape(5,3)*.03
    extrinsic=np.eye(4);extrinsic[:3,3]=[.1,.2,.3]
    parameter=ExtrinsicBodyPoses(poses,extrinsic)
    for active in ([0,2,4],[1,3]):
        view=parameter.active_view(active);mapping=view.tangent_map(poses).toarray()
        assert mapping.shape==(30,6*len(active)) and np.linalg.matrix_rank(mapping)==6*len(active)
        inactive=np.setdiff1d(np.arange(5),active)
        step=(mapping@np.random.default_rng(13).normal(size=mapping.shape[1])).reshape(5,6)*.01
        final=view.retract(poses,step)
        np.testing.assert_array_equal(final[inactive],poses[inactive])
        e,b=parameter.decompose(final)
        np.testing.assert_allclose(e@b,final,atol=1e-14)
        np.testing.assert_allclose(b[0],parameter.anchor_body,atol=1e-14)
        if 0 not in active:np.testing.assert_allclose(e,extrinsic,atol=1e-14)
        eps=1e-7
        plus=view.retract(poses,step*eps);minus=view.retract(poses,-step*eps)
        delta=plus@np.linalg.inv(minus)
        numeric=np.column_stack((Rotation.from_matrix(delta[:,:3,:3]).as_rotvec(),delta[:,:3,3]))/(2*eps)
        np.testing.assert_allclose(numeric,step,atol=2e-9)


def test_subset_solver_moves_only_planned_camera_and_keeps_shared_composition():
    class Difference:
        def evaluate(self,poses,jacobian):
            error=np.array([(poses[1,0,3]-poses[0,0,3]-.08)/.01])
            jac=np.zeros((1,12));jac[0,[3,9]]=[-100,100]
            return error,jac if jacobian else None,np.arange(12)[None]
    poses=np.repeat(np.eye(4)[None],3,axis=0);factor=ExtrinsicBodyPoses(poses,np.eye(4))
    final,history=solve_pose_system(poses,poses,Difference(),None,4,parameterization=factor.active_view([1]))
    np.testing.assert_array_equal(final[[0,2]],poses[[0,2]])
    assert abs(final[1,0,3]-.08)<.001 and any(r['accepted'] for r in history)
