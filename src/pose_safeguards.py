"""Soft motion constraints and independent patch checks for camera-only BA.

All priors act on camera corrections. No physical LiDAR poses or rays change.
Validation patches never contribute a Jacobian to the pose solve.
"""
import numpy as np
from scipy.spatial.transform import Rotation

from src.pose_parameterization import adjoint


def robust_cost(residual):
    return 8 * (np.sqrt(1 + (residual / 2) ** 2) - 1)


def skew(v):
    x, y, z = v
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def inverse_left_jacobian(phi):
    theta = np.linalg.norm(phi)
    k = skew(phi)
    coefficient = (1/12 + theta**2/720 if theta < 1e-4 else
                   (1 - .5*theta/np.tan(.5*theta))/theta**2)
    return np.eye(3) - .5*k + coefficient*(k@k)


class RelativeCorrectionPrior:
    """Penalize differences between SE(3) corrections D_i=C_i*inverse(C_i^0).

    D_i^-1*D_j is invariant to a common left camera/extrinsic update. The
    reference trajectory's motion is retained softly, without smoothing raw
    poses themselves. Analytic Jacobians use left camera tangents [w, v].
    """
    def __init__(self, initial, timestamps, position_sigma=.05,
                 rotation_sigma=np.deg2rad(1.), movable=None):
        self.inverse_initial = np.linalg.inv(initial)
        times = np.asarray(timestamps, dtype=float)
        order = np.argsort(times)
        if len(times) < 2 or np.any(np.diff(times[order]) <= 0):
            raise ValueError('Relative camera prior needs ordered distinct times')
        pairs = [(int(order[i]), int(order[i+stride]))
                 for stride in (1, 4, 12) for i in range(len(order)-stride)]
        if movable is not None:
            active = set(np.asarray(movable).tolist())
            pairs = [(a,b) for a,b in pairs if a in active or b in active]
        self.pairs = np.asarray(pairs, dtype=int).reshape(-1, 2)
        duration = abs(times[self.pairs[:, 1]]-times[self.pairs[:, 0]])
        reference_dt = np.median(np.diff(times[order]))
        uncertainty = np.sqrt(np.maximum(1., duration/reference_dt))
        self.sigma = uncertainty[:, None]*np.array([rotation_sigma]*3+[position_sigma]*3)

    def evaluate(self, poses, jacobian):
        corrections = poses @ self.inverse_initial
        a, b = self.pairs.T
        inverse_a = np.linalg.inv(corrections[a])
        relative = inverse_a @ corrections[b]
        phi = Rotation.from_matrix(relative[:, :3, :3]).as_rotvec()
        residual = np.column_stack((phi, relative[:, :3, 3])) / self.sigma
        columns = np.column_stack((6*a[:, None]+np.arange(6), 6*b[:, None]+np.arange(6)))
        columns = np.repeat(columns, 6, axis=0)
        if not jacobian:
            return residual.ravel(), None, columns
        jac = np.empty((len(a), 6, 12))
        for row in range(len(a)):
            local = np.zeros((6,6))
            local[:3,:3] = inverse_left_jacobian(phi[row])
            local[3:,:3] = -skew(relative[row,:3,3])
            local[3:,3:] = np.eye(3)
            block = (local @ adjoint(inverse_a[row])) / self.sigma[row,:,None]
            jac[row] = np.column_stack((-block, block))
        return residual.ravel(), jac.reshape(-1,12), columns


class WeightedPhoto:
    def __init__(self, term, scale):
        self.term = term
        self.normalization_scale = np.asarray(scale)

    def __getattr__(self, name):
        return getattr(self.term, name)

    def evaluate(self, poses, jacobian):
        return self.term.evaluate(poses, jacobian)


def normalize_patch_photo(patch, reference_samples=128):
    a, b = patch.a.cpu().numpy(), patch.b.cpu().numpy()
    count = .5*np.bincount(np.r_[a,b], minlength=len(patch.images))
    scale = np.sqrt(np.minimum(1., reference_samples / np.maximum(1., .5*(count[a]+count[b]))))
    return WeightedPhoto(patch, scale)


def normalize_ray_photo(photo, cameras, reference_samples=128):
    if photo is None:
        return None
    ids = np.repeat(photo.ids, 3)
    count = np.bincount(ids, minlength=cameras)
    return WeightedPhoto(photo, np.sqrt(np.minimum(1., reference_samples / np.maximum(1.,count[ids]))))


class PatchValidation:
    """Reject a camera step if its separate patch set worsens substantially."""
    def __init__(self, patch, relative_tolerance=.05, absolute_tolerance=.02, min_patches=6):
        self.patch = patch
        self.a = patch.a.cpu().numpy()
        self.b = patch.b.cpu().numpy()
        self.cameras = len(patch.images)
        self.count = np.bincount(np.r_[self.a, self.b], minlength=self.cameras)
        groups = getattr(patch,'groups',np.arange(len(self.a)//5))
        independent = np.unique(np.column_stack((np.r_[self.a[::5],self.b[::5]],np.r_[groups,groups])),axis=0)
        self.independent_groups = np.bincount(independent[:,0],minlength=self.cameras)
        self.supported = self.independent_groups >= min_patches
        self.relative_tolerance = relative_tolerance
        self.absolute_tolerance = absolute_tolerance

    def statistics(self, poses):
        residual = self.patch.evaluate(poses, jacobian=False)[0]
        finite = np.isfinite(residual)
        cost = np.where(finite, robust_cost(np.where(finite,residual,0.)), 1e6)
        total = np.bincount(np.r_[self.a,self.b], weights=np.r_[cost,cost], minlength=self.cameras)
        return total / np.maximum(1,self.count)

    def filter_candidate(self, poses, candidate, movable, baseline=None):
        baseline = self.statistics(poses) if baseline is None else baseline
        result = candidate.copy()
        eligible = np.zeros(self.cameras,dtype=bool); eligible[movable] = True
        reset = np.zeros(self.cameras,dtype=bool)
        # Resetting one endpoint also changes its neighbors' validation costs.
        # Iterate until every changed, supported camera passes its own check.
        for _ in range(self.cameras+1):
            values = self.statistics(result)
            changed = (np.abs(result-poses).max(axis=(1,2)) > 1e-12)
            limit = baseline*(1+self.relative_tolerance)+self.absolute_tolerance
            bad = eligible & changed & self.supported & (values > limit)
            if not bad.any():
                return result, dict(rolled_back=np.flatnonzero(reset).tolist(),
                    supported_cameras=int(self.supported.sum()))
            result[bad] = poses[bad]
            reset |= bad
        raise RuntimeError('Camera validation rollback failed to stabilize')


def prepare_pose_safeguards(patch, photo, initial, timestamps, settings, rng, *, movable=None):
    """Return solve terms without changing any legacy/off behavior."""
    mode = settings.pose_safeguard
    prior = validation = None
    if mode == 'off':
        return patch, photo, prior, validation
    if mode in ('validation','both'):
        patch, check = patch.split_validation(rng, settings.validation_fraction)
        validation = PatchValidation(check, settings.validation_relative_tolerance,
                                     settings.validation_absolute_tolerance, settings.validation_min_patches)
    # A fixed reference count avoids overriding motion priors merely because
    # one view happens to yield more correlated pixels. Sparse views are never
    # amplified. Applied equally to every enabled safeguard arm.
    patch = normalize_patch_photo(patch, settings.photo_reference_samples)
    photo = normalize_ray_photo(photo, len(initial), settings.photo_reference_samples)
    if mode in ('relative','both'):
        prior = RelativeCorrectionPrior(initial, timestamps, settings.relative_position_sigma,
            settings.relative_rotation_sigma, movable=movable)
    return patch, photo, prior, validation


def frame_term_cost(term, poses, cameras, *, pair_term=False):
    if term is None:
        return np.zeros(cameras)
    residual = term.evaluate(poses,jacobian=False)[0]
    cost = robust_cost(residual)*np.asarray(getattr(term,'normalization_scale',1.))**2
    if pair_term:
        if isinstance(term,RelativeCorrectionPrior):
            a,b = np.repeat(term.pairs,6,axis=0).T
        else:
            a,b = term.a.cpu().numpy(),term.b.cpu().numpy()
        return .5*np.bincount(np.r_[a,b],weights=np.r_[cost,cost],minlength=cameras)
    return np.bincount(np.repeat(term.ids,3),weights=cost,minlength=cameras)
