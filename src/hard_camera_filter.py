"""Patch gross-error rejection, guarded camera BA and strict map whitelists.

Photometric residuals are correlated and not calibrated pixel-coordinate
observations. Thresholds below are robust experimental cutoffs, not chi-square
significance tests or estimates of ground-truth camera accuracy.
"""
import numpy as np

from src.camera_confidence import patch_information
from src.pose_safeguards import robust_cost
from src.pose_solver import solve_pose_system
from src.shared_surface_patch import sample_images


def robust_cutoff(values, floor=2., multiplier=3.):
    finite=np.asarray(values)[np.isfinite(values)]
    if not len(finite):return floor,dict(median=None,mad=None)
    median=float(np.median(finite));mad=float(1.4826*np.median(abs(finite-median)))
    return max(floor,median+multiplier*mad),dict(median=median,mad=mad)


def patch_errors(patch, poses):
    residual=patch.evaluate(poses,False)[0].reshape(-1,5)
    return np.sqrt(np.mean(residual**2,axis=1))


def endpoint_statistics(camera, other, groups, errors, threshold, count, anchors):
    """One vote per source group; repeated pixels/target views are not independent."""
    keep=np.asarray(anchors,dtype=bool)[other]
    camera,other,groups,errors=[v[keep] for v in (camera,other,groups,errors)]
    result=dict(groups=np.zeros(count,dtype=int),inlier_groups=np.zeros(count,dtype=int),
        inlier_ratio=np.zeros(count),anchors=np.zeros(count,dtype=int),cost=np.full(count,1e6))
    if not len(camera):return result
    keys,inverse=np.unique(np.column_stack((camera,groups)),axis=0,return_inverse=True)
    n=np.bincount(inverse,minlength=len(keys))
    good=np.isfinite(errors)&(errors<=threshold)
    vote=np.bincount(inverse,weights=good,minlength=len(keys))/n
    costs=robust_cost(np.where(np.isfinite(errors),errors,0.));costs[~np.isfinite(errors)]=1e6
    group_cost=np.bincount(inverse,weights=costs,minlength=len(keys))/n
    result['groups']=np.bincount(keys[:,0],minlength=count)
    result['inlier_groups']=np.bincount(keys[vote>=.5,0],minlength=count)
    result['inlier_ratio']=result['inlier_groups']/np.maximum(1,result['groups'])
    result['cost']=np.bincount(keys[:,0],weights=group_cost,minlength=count)/np.maximum(1,result['groups'])
    # Require at least three distinct inlier groups on an edge before treating
    # the other camera as a supporting anchor.
    edge=np.unique(np.column_stack((camera[good],other[good],groups[good])),axis=0)
    if len(edge):
        pair,number=np.unique(edge[:,:2],axis=0,return_counts=True)
        result['anchors']=np.bincount(pair[number>=3,0],minlength=count)
    return result


def fit_statistics(patch, poses, threshold, anchors):
    a,b=patch.a[::5].cpu().numpy(),patch.b[::5].cpu().numpy()
    error=patch_errors(patch,poses)
    return endpoint_statistics(np.r_[a,b],np.r_[b,a],np.r_[patch.groups,patch.groups],
        np.r_[error,error],threshold,len(poses),anchors)


class RayInliers:
    def __init__(self, term, mask):
        self.term=term;self.keep=np.repeat(mask,3);self.ids=term.ids[mask]

    def evaluate(self, poses, jacobian):
        error,jac,ids=self.term.evaluate(poses,jacobian)
        return error[self.keep],None if jac is None else jac[self.keep],None if ids is None else ids[self.keep]


class GrossValidation:
    """Camera-step checks on unused patches, including coordinated updates."""
    def __init__(self, patch, poses, k, threshold, anchors, eligible=None):
        self.patch,self.reference,self.k,self.threshold=patch,poses.copy(),k,threshold
        self.anchors=np.asarray(anchors,dtype=bool);self.cameras=len(poses)
        self.eligible=np.ones(self.cameras,dtype=bool) if eligible is None else eligible
        if patch is not None:
            self.xyz=patch.xyz.cpu().numpy();self.point=np.arange(len(self.xyz))
            self.a,self.b=patch.a.cpu().numpy(),patch.b.cpu().numpy()
            self.a0=sample_images(patch.images,poses,self.xyz,k,self.a,self.point)
            self.b0=sample_images(patch.images,poses,self.xyz,k,self.b,self.point)
        self.base=self.evaluate(poses)
        self.supported=(self.base['groups']>=6)&(self.base['anchors']>=3)&self.eligible

    def evaluate(self, poses):
        if self.patch is None:
            return dict(groups=np.zeros(self.cameras,dtype=int),inlier_groups=np.zeros(self.cameras,dtype=int),
                inlier_ratio=np.zeros(self.cameras),anchors=np.zeros(self.cameras,dtype=int),cost=np.full(self.cameras,1e6))
        a1=sample_images(self.patch.images,poses,self.xyz,self.k,self.a,self.point)
        b1=sample_images(self.patch.images,poses,self.xyz,self.k,self.b,self.point)
        def rms(a,b):
            r=(a['value']-b['value'])/.06
            r[~(a['valid']&b['valid'])]=np.inf
            return np.sqrt(np.mean(r.reshape(-1,5)**2,axis=1))
        joint=rms(a1,b1)
        # Do not blame a correct shared-extrinsic move because replacing a
        # single endpoint alone breaks its coordination with other cameras.
        source=np.minimum(joint,rms(a1,self.b0));target=np.minimum(joint,rms(self.a0,b1))
        return endpoint_statistics(np.r_[self.a[::5],self.b[::5]],np.r_[self.b[::5],self.a[::5]],
            np.r_[self.patch.groups,self.patch.groups],np.r_[source,target],self.threshold,self.cameras,self.anchors)

    def statistics(self, poses):return self.evaluate(poses)['cost']

    def filter_candidate(self, poses, candidate, movable, baseline=None):
        result=candidate.copy();rolled_back=set()
        active=np.zeros(self.cameras,dtype=bool);active[movable]=True
        limit=self.base['cost']*1.10+.02
        for _ in range(4):
            value=self.evaluate(result)
            changed=abs(result-poses).max(axis=(1,2))>1e-12
            bad=active&changed&((~self.supported)|(value['inlier_ratio']<.70)|(value['cost']>limit))
            if not bad.any():break
            ids=np.flatnonzero(bad);rolled_back.update(ids.tolist());result[ids]=poses[ids]
        value=self.evaluate(result)
        changed=abs(result-poses).max(axis=(1,2))>1e-12
        bad=active&changed&((~self.supported)|(value['inlier_ratio']<.70)|(value['cost']>limit))
        if bad.any():
            rolled_back.update(np.flatnonzero(changed).tolist());result=poses.copy()
        return result,dict(rolled_back=sorted(rolled_back),supported_cameras=int(self.supported.sum()))


def solve_gross_ba(poses, reference, patch, photo, check, k, *, steps=3, anchors=None,
                   parameterization=None,movable=None,rotation_sigma=.06,position_sigma=.20):
    """One diagnostic proposal, then inlier-only guarded refinement from input.

    Total LM attempts remain3for train and4for queries. The proposal is never
    written to native cameras. Geometry and associations stay frozen throughout.
    """
    if steps<2:raise ValueError('Gross-error BA needs a proposal and refinement')
    anchors=np.ones(len(poses),dtype=bool) if anchors is None else np.asarray(anchors,dtype=bool)
    coarse,coarse_history=solve_pose_system(poses,reference,patch,photo,1,
        pose_rotation_sigma=rotation_sigma,pose_position_sigma=position_sigma,
        parameterization=parameterization,movable_cameras=movable)
    rms=patch_errors(patch,coarse);threshold,scale=robust_cutoff(rms)
    keep=np.isfinite(rms)&(rms<=threshold)
    if not keep.any():raise ValueError('No inlier patches after gross-error detection')
    clean=patch.subset(keep)
    ray_report=dict(total=0,kept=0,threshold=None)
    clean_photo=None
    if photo is not None:
        errors=photo.evaluate(coarse,False)[0].reshape(-1,3)
        ray_rms=np.sqrt(np.mean(errors**2,axis=1))
        ray_threshold,_=robust_cutoff(ray_rms)
        ray_keep=np.isfinite(ray_rms)&(ray_rms<=ray_threshold)
        if ray_keep.any():clean_photo=RayInliers(photo,ray_keep)
        ray_report=dict(total=len(ray_keep),kept=int(ray_keep.sum()),threshold=ray_threshold)
    info=patch_information(clean,coarse,k)
    eligible=(info['fit_groups']>=12)&(info['neighbors']>=3)&(info['image_cells']>=4)&\
             (info['translation_min']>=.002)&(info['translation_condition']>=1e-5)
    guard=GrossValidation(check,poses,k,threshold,anchors,eligible)
    refined,history=solve_pose_system(poses,reference,clean,clean_photo,steps-1,
        pose_rotation_sigma=rotation_sigma,pose_position_sigma=position_sigma,
        parameterization=parameterization,movable_cameras=movable,validation=guard)
    for item in coarse_history:item.update(phase='gross_proposal',diagnostic_only=True)
    for item in history:item.update(phase='inlier_refinement')
    info=patch_information(clean,refined,k)
    stats=fit_statistics(patch,refined,threshold,anchors)
    validation=guard.evaluate(refined)
    proposal=dict(fit_patch_total=patch.patch_count,fit_patch_kept=clean.patch_count,
        fit_patch_rejected=int((~keep).sum()),patch_rms_threshold=threshold,scale=scale,
        sh_rays=ray_report,inner_lm_attempts=steps,
        rolled_back_cameras=sorted({i for row in history for i in row.get('validation_rolled_back_trials',[])}))
    return refined,coarse_history+history,dict(proposal=proposal,info=info,fit=stats,
        validation=validation,validation_before=guard.base,guard=guard)


class HardCameraFilter:
    config=dict(mode='hard',fit_min_groups=12,validation_min_groups=6,min_anchors=3,
        min_image_cells=4,min_translation_information=.002,min_translation_condition=1e-5,
        min_inlier_ratio=.70,recovery_rounds=2,cutoff_floor=2.,cutoff_mad_multiplier=3.,
        source_policy='Uniform over fixed whitelist; rejected views have zero probability; no forced coverage admission',
        scale_scope='Correlated photometric patch RMS,MAD; not pixel-coordinate chi-square or ground-truth pose confidence')

    def __init__(self,count,seed=3721,state=None):
        self.count=count;self.rng=np.random.default_rng(seed+910003)
        self.whitelist=np.ones(count,dtype=bool);self.rounds=0;self.streak=np.zeros(count,dtype=int)
        self.visits=np.zeros(count,dtype=int);self.neighbor_calls=self.neighbor_filtered=self.neighbor_empty=0
        if state is not None:
            if state.get('mode')!='hard':raise ValueError('Wrong camera filter checkpoint mode')
            for key in ('whitelist','streak','visits'):setattr(self,key,np.asarray(state[key]).copy())
            if len(self.whitelist)!=count:raise ValueError('Hard-filter camera count changed')
            self.rounds=state['rounds'];self.rng.bit_generator.state=state['rng']
            for key in ('neighbor_calls','neighbor_filtered','neighbor_empty'):setattr(self,key,state.get(key,0))

    def state_dict(self):
        return dict(mode='hard',whitelist=self.whitelist.copy(),streak=self.streak.copy(),visits=self.visits.copy(),
            rounds=self.rounds,rng=self.rng.bit_generator.state,neighbor_calls=self.neighbor_calls,
            neighbor_filtered=self.neighbor_filtered,neighbor_empty=self.neighbor_empty)

    def select(self,original):
        allowed=np.flatnonzero(self.whitelist)
        if not len(allowed):raise RuntimeError('Hard camera whitelist is empty; refusing unapproved RGB training')
        selected=int(original) if not self.rounds else int(self.rng.choice(allowed))
        self.visits[selected]+=1;return selected

    def neighbor(self,candidates):
        candidates=np.asarray(candidates,dtype=int);allowed=candidates[self.whitelist[candidates]]
        self.neighbor_calls+=1;self.neighbor_filtered+=len(candidates)-len(allowed)
        if not len(allowed):self.neighbor_empty+=1;return None
        return int(self.rng.choice(allowed))

    def update(self,report,before,after,initial):
        info,fit,check=report['info'],report['fit'],report['validation']
        passed=(fit['inlier_groups']>=12)&(fit['anchors']>=3)&(fit['inlier_ratio']>=.70)&\
            (check['inlier_groups']>=6)&(check['anchors']>=3)&(check['inlier_ratio']>=.70)&\
            (info['image_cells']>=4)&(info['translation_min']>=.002)&(info['translation_condition']>=1e-5)&\
            (check['cost']<=report['validation_before']['cost']*1.10+.02)
        self.streak=np.where(passed,self.streak+1,0)
        self.whitelist=passed&(self.whitelist|(self.streak>=2)) if self.rounds else passed
        self.rounds+=1
        centers=np.linalg.inv(after)[:,:3,3]
        data=dict(whitelisted=self.whitelist.copy(),passed=passed,recovery_streak=self.streak.copy(),
            previous_map_visits=self.visits.copy(),position_from_init_m=np.linalg.norm(centers-np.linalg.inv(initial)[:,:3,3],axis=1),
            position_step_m=np.linalg.norm(centers-np.linalg.inv(before)[:,:3,3],axis=1),**info)
        for prefix,values in (('fit',fit),('validation',check)):
            data.update({prefix+'_'+key:value for key,value in values.items()})
        summary=dict(round=self.rounds,whitelisted=int(self.whitelist.sum()),rejected=int((~self.whitelist).sum()),
            neighbor_filter=dict(calls=self.neighbor_calls,filtered=self.neighbor_filtered,empty=self.neighbor_empty),**report['proposal'])
        self.visits[:]=0;self.neighbor_calls=self.neighbor_filtered=self.neighbor_empty=0
        return data,summary
