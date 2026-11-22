import numpy as np
from scipy.spatial.transform import Rotation

from src.pose_parameterization import ExtrinsicBodyPoses
from src.pose_solver import solve_pose_system


def setup():
    poses=np.repeat(np.eye(4)[None],3,axis=0)
    poses[:,:3,:3]=Rotation.from_euler('xyz',[[.1,.2,-.1],[-.1,.05,.2],[.2,-.1,.03]]).as_matrix()
    poses[:,:3,3]=[[.1,.2,.3],[-.2,.4,.1],[.3,-.2,.4]]
    e=np.eye(4);e[:3,:3]=Rotation.from_euler('xyz',[.2,.3,-.1]).as_matrix();e[:3,3]=[.1,-.2,.3]
    return poses,e


def test_factorization_gauge_and_camera_composition():
    poses,e=setup();factor=ExtrinsicBodyPoses(poses,e,anchor=1)
    actual,bodies=factor.decompose(poses)
    np.testing.assert_allclose(actual,e,atol=1e-14)
    np.testing.assert_allclose(actual@bodies,poses,atol=1e-14)
    assert np.linalg.matrix_rank(factor.tangent_map(poses).toarray())==18
    step=np.random.default_rng(1).normal(size=(3,6))*.01
    moved=factor.retract(poses,step);updated,aux=factor.decompose(moved)
    np.testing.assert_allclose(aux[1],factor.anchor_body,atol=1e-14)
    np.testing.assert_allclose(updated@aux,moved,atol=1e-14)
    assert np.linalg.norm(updated-e)>.001


def test_analytic_shared_and_body_tangents_match_finite_differences():
    poses,e=setup();factor=ExtrinsicBodyPoses(poses,e)
    u=np.random.default_rng(7).normal(size=18)
    camera_step=(factor.tangent_map(poses)@u).reshape(3,6)
    eps=1e-7
    plus=factor.retract(poses,camera_step*eps);minus=factor.retract(poses,-camera_step*eps)
    transforms=plus@np.linalg.inv(minus)
    numeric=np.column_stack((Rotation.from_matrix(transforms[:,:3,:3]).as_rotvec(),transforms[:,:3,3]))/(2*eps)
    np.testing.assert_allclose(numeric,camera_step,atol=1e-6,rtol=1e-6)


def test_same_camera_objective_has_same_simple_optimum():
    class Difference:
        def evaluate(self,poses,jacobian):
            residual=np.array([(poses[1,0,3]-poses[0,0,3]-.08)/.01])
            jac=np.zeros((1,12));jac[0,[3,9]]=[-100,100]
            return residual,jac if jacobian else None,np.arange(12)[None]
    poses=np.repeat(np.eye(4)[None],2,axis=0)
    factor=ExtrinsicBodyPoses(poses,np.eye(4))
    direct,_=solve_pose_system(poses,poses,Difference(),None,steps=8)
    composed,_=solve_pose_system(poses,poses,Difference(),None,steps=8,parameterization=factor)
    np.testing.assert_allclose(composed,direct,atol=1e-5)
