import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.spatial.transform import Rotation

from src.pose_parameterization import ExtrinsicBodyPoses
from src.pose_safeguards import RelativeCorrectionPrior, PatchValidation, normalize_ray_photo, frame_term_cost, robust_cost
from src.pose_solver import left_increment, solve_pose_system
from src.surface_patch_pose import SurfacePatchPhoto


def camera_table():
    poses = np.repeat(np.eye(4)[None],3,axis=0)
    poses[:,:3,:3] = Rotation.from_euler('xyz',[[.1,.2,.3],[-.3,.1,.1],[.2,-.1,.4]]).as_matrix()
    poses[:,:3,3] = [[1.,2.,3.],[-2.,1.,.5],[2.,-.5,1.]]
    return poses


def test_relative_prior_preserves_shared_extrinsic_and_original_motion():
    initial = camera_table()
    prior = RelativeCorrectionPrior(initial,[0.,.5,2.])
    shared = left_increment(np.eye(4),np.array([.2,-.1,.3,.5,-.2,.4]))
    np.testing.assert_allclose(prior.evaluate(shared@initial,False)[0],0,atol=1e-13)
    moved = initial.copy(); moved[1] = left_increment(moved[1],[.03,.02,-.01,.1,-.02,.04])
    np.testing.assert_allclose(prior.evaluate(shared@moved,False)[0],prior.evaluate(moved,False)[0],atol=1e-12)


def test_relative_prior_analytic_camera_jacobian():
    initial = camera_table()
    poses = np.array([left_increment(p,s) for p,s in zip(initial,np.random.default_rng(3).normal(size=(3,6))*.1)])
    prior = RelativeCorrectionPrior(initial,[0.,.5,1.])
    residual,jac,columns = prior.evaluate(poses,True)
    matrix = coo_matrix((jac.ravel(),(np.repeat(np.arange(len(residual)),12),columns.ravel())),shape=(len(residual),18)).toarray()
    epsilon = 1e-7
    for column in range(18):
        step = np.zeros(6); step[column%6] = epsilon
        plus,minus = poses.copy(),poses.copy()
        plus[column//6] = left_increment(poses[column//6],step)
        minus[column//6] = left_increment(poses[column//6],-step)
        numeric = (prior.evaluate(plus,False)[0]-prior.evaluate(minus,False)[0])/(2*epsilon)
        np.testing.assert_allclose(numeric,matrix[:,column],rtol=1e-5,atol=1e-6)


class ValidationPixels:
    def __init__(self, targets):
        self.images = [None]*len(targets)
        self.a = torch.arange(len(targets)).repeat_interleave(30)
        self.b = self.a
        self.targets = np.asarray(targets)

    def evaluate(self,poses,jacobian):
        residual = ((poses[:,0,3]-self.targets)/.01)[self.a.numpy()]
        return residual,None,None


def test_validation_rolls_back_only_degrading_camera():
    poses = np.repeat(np.eye(4)[None],3,axis=0)
    guard = PatchValidation(ValidationPixels([.1,-.1,0.]))
    candidate = poses.copy(); candidate[:2,0,3] = .05
    accepted,report = guard.filter_candidate(poses,candidate,np.arange(3))
    assert accepted[0,0,3] == .05 and accepted[1,0,3] == 0
    assert report['rolled_back'] == [1]
    np.testing.assert_array_equal(candidate[:2,0,3],[.05,.05])


def test_factorized_solver_keeps_camera_rollback_on_its_manifold():
    class Fit:
        def evaluate(self,poses,jacobian):
            residual = np.array([(poses[1,0,3]-poses[0,0,3]-.08)/.01])
            jac = np.zeros((1,12)); jac[0,[3,9]] = [-100,100]
            return residual,jac,np.arange(12)[None]
    poses = np.repeat(np.eye(4)[None],2,axis=0)
    factor = ExtrinsicBodyPoses(poses,np.eye(4))
    guard = PatchValidation(ValidationPixels([-.1,-.1]))
    result,history = solve_pose_system(poses,poses,Fit(),None,3,parameterization=factor,validation=guard)
    assert result[0,0,3] < 0 and result[1,0,3] == 0
    extrinsic,bodies = factor.decompose(result)
    np.testing.assert_allclose(extrinsic@bodies,result,atol=1e-14)
    assert any(1 in row['validation_rolled_back_trials'] for row in history)


def test_validation_split_keeps_repeated_source_patch_groups_disjoint():
    patch = SurfacePatchPhoto.__new__(SurfacePatchPhoto)
    patch.images = torch.zeros(2,10,10)
    patch.patch_count = 6
    patch.groups = np.repeat([1,2,3],2)
    patch.xyz = torch.zeros(30,3)
    patch.a = torch.zeros(30,dtype=torch.long)
    patch.b = torch.ones(30,dtype=torch.long)
    patch.columns = np.tile(np.arange(12),(30,1))
    fit,check = patch.split_validation(np.random.default_rng(7),.3)
    assert not np.intersect1d(fit.groups,check.groups).size
    assert fit.patch_count+check.patch_count == 6
    assert len(fit.xyz)+len(check.xyz) == 30


def test_photo_normalization_preserves_robust_outlier_threshold():
    class Rays:
        ids = np.repeat(np.arange(2),256)
        def evaluate(self,poses,jacobian):
            return np.full(len(self.ids)*3,10.),None,None
    term = normalize_ray_photo(Rays(),2,128)
    total = frame_term_cost(term,np.repeat(np.eye(4)[None],2,axis=0),2)
    np.testing.assert_allclose(total,128*robust_cost(10.),rtol=1e-12)
