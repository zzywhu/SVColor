"""Training-only camera diagnostics and reversible map-sampling weights.

Confidence is evidence from the current frozen field, not pose ground truth.
Every camera remains in BA. Only map sampling and native map-NCC neighbors
are gated; query images never enter this controller.
"""
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from src.shared_surface_patch import sample_images
from src.surface_patch_pose import SurfacePatchPhoto
from src.pose_safeguards import robust_cost


def validation_patch(images, depths_query, poses, k, fit_patch, rng, *, pairs=None):
    """Fresh source patches, spatially disjoint from all BA fit centers."""
    try:
        check=SurfacePatchPhoto(None,images,poses,k,rng,centers=96,per_pair=12,surface_query=depths_query,pairs=pairs)
    except ValueError as error:
        if str(error) not in ('No mutually visible candidate patches','All patches failed the depth or visibility check'):raise
        return None
    def centers(term):
        camera=term.a[::5].cpu().numpy();xyz=term.xyz[::5].cpu().numpy()
        q=np.einsum('nij,nj->ni',poses[camera,:3,:3],xyz)+poses[camera,:3,3]
        return camera,q[:,:2]/q[:,2:]*k.diagonal()[:2]+k[:2,2]
    source,uv=centers(fit_patch);other,pixel=centers(check)
    keep=np.ones(check.patch_count,dtype=bool)
    for camera in np.unique(other):
        fit=uv[source==camera]
        if not len(fit):continue
        ids=np.flatnonzero(other==camera)
        # The five-sample footprints extend2pixels from each center; a6pixel
        # separation prevents source bilinear neighborhoods from overlapping.
        distance,_=cKDTree(fit).query(pixel[ids],k=1,p=np.inf)
        keep[ids]=distance>6
    return check.subset(keep) if keep.any() else None


def independent_validation(patch, before, after, k):
    cameras=len(before)
    empty=dict(before=np.zeros(cameras),after=np.zeros(cameras),joint_after=np.zeros(cameras),groups=np.zeros(cameras,dtype=int))
    if patch is None:return empty
    xyz=patch.xyz.cpu().numpy();point=np.arange(len(xyz))
    a,b=patch.a.cpu().numpy(),patch.b.cpu().numpy()
    a0=sample_images(patch.images,before,xyz,k,a,point)
    b0=sample_images(patch.images,before,xyz,k,b,point)
    a1=sample_images(patch.images,after,xyz,k,a,point)
    b1=sample_images(patch.images,after,xyz,k,b,point)
    groups=np.repeat(patch.groups,5)
    ids=np.r_[a,b]
    keys=np.column_stack((ids,np.r_[groups,groups]))
    unique,inverse=np.unique(keys,axis=0,return_inverse=True)
    baseline=robust_cost((a0['value']-b0['value'])/.06)
    # Each endpoint is evaluated against the OTHER endpoint's pre-BA pose.
    # A bad neighbor update cannot be charged to this camera's own update.
    updated=np.r_[robust_cost((a1['value']-b0['value'])/.06),
                  robust_cost((a0['value']-b1['value'])/.06)]
    valid=np.r_[a1['valid']&b0['valid'],a0['valid']&b1['valid']]
    updated[~valid]=1e6
    joint=robust_cost((a1['value']-b1['value'])/.06)
    joint[~(a1['valid']&b1['valid'])]=1e6
    count=np.bincount(inverse,minlength=len(unique))
    n=np.bincount(unique[:,0],minlength=cameras)
    def mean(values):
        group_cost=np.bincount(inverse,weights=values,minlength=len(unique))/count
        return np.bincount(unique[:,0],weights=group_cost,minlength=cameras)/np.maximum(1,n)
    return dict(before=mean(np.r_[baseline,baseline]),after=mean(updated),joint_after=mean(np.r_[joint,joint]),groups=n)


def patch_information(patch, poses, k):
    """Block-local photometric information; no priors, damping or SH terms.

    Other cameras are conditioned on their current values. Rotation is locally
    marginalized before reporting translation information. This is deliberately
    NOT described as full joint BA covariance.
    """
    cameras=len(poses)
    residual,jac,_=patch.evaluate(poses,True)
    a,b=patch.a.cpu().numpy(),patch.b.cpu().numpy()
    valid=np.isfinite(residual)&np.isfinite(jac).all(1)
    weight=np.zeros(len(residual));weight[valid]=(1+(residual[valid]/2)**2)**(-.25)
    h=np.zeros((cameras,6,6))
    scales=np.array([.02]*3+[.10]*3)
    for ids,values in ((a,jac[:,:6]),(b,jac[:,6:])):
        values=np.where(valid[:,None],values,0)*weight[:,None]*scales
        np.add.at(h,ids,np.einsum('ni,nj->nij',values,values))
    counts=np.bincount(np.r_[a,b],minlength=cameras)
    h/=np.maximum(1,counts)[:,None,None]
    rr=h[:,:3,:3];tr=h[:,3:,:3]
    translation=h[:,3:,3:]-tr@np.linalg.pinv(rr,rcond=1e-8)@tr.transpose(0,2,1)
    eigen=np.linalg.eigvalsh((translation+translation.transpose(0,2,1))*.5).clip(0)
    group=np.repeat(patch.groups,5)
    independent=np.unique(np.column_stack((np.r_[a,b],np.r_[group,group])),axis=0)
    groups=np.bincount(independent[:,0],minlength=cameras)
    pairs=np.unique(np.column_stack((np.r_[a,b],np.r_[b,a])),axis=0)
    neighbors=np.bincount(pairs[:,0],minlength=cameras)
    centers=patch.xyz[::5].cpu().numpy()
    aa,bb=a[::5],b[::5]
    xyz=np.concatenate((centers,centers));ids=np.r_[aa,bb]
    q=np.einsum('nij,nj->ni',poses[ids,:3,:3],xyz)+poses[ids,:3,3]
    uv=q[:,:2]/np.maximum(q[:,2:],.01)*k.diagonal()[:2]+k[:2,2]
    height,width=patch.images.shape[-2:]
    cell=np.floor(uv/np.array([width,height])*4).astype(int).clip(0,3)
    cells=np.unique(np.column_stack((ids,cell[:,0]+4*cell[:,1])),axis=0)
    coverage=np.bincount(cells[:,0],minlength=cameras)
    return dict(translation_min=eigen[:,0],translation_max=eigen[:,-1],
        translation_condition=eigen[:,0]/np.maximum(eigen[:,-1],1e-12),
        fit_groups=groups,neighbors=neighbors,image_cells=coverage)


class CameraConfidence:
    config=dict(ema=.6,min_weight=.10,bad_rounds=2,recovery_rounds=2,max_paused_fraction=.15,
        temporal_group_size=24,min_active_per_group=2,validation_min_groups=6,
        validation_relative_tolerance=.10,validation_absolute_tolerance=.05,ncc_min_weight=.3,
        information_rotation_scale_rad=.02,information_translation_scale_m=.10,
        scope='Training patch Jacobians and fresh disjoint source validation; not ground-truth pose confidence')

    def __init__(self, count, seed=3721, state=None):
        self.count=count;self.rng=np.random.default_rng(seed+900003)
        self.score=np.ones(count);self.weights=np.ones(count);self.paused=np.zeros(count,dtype=bool)
        self.bad=np.zeros(count,dtype=int);self.good=np.zeros(count,dtype=int)
        self.previous_update=np.zeros((count,3));self.visits=np.zeros(count,dtype=int)
        self.rounds=0;self.neighbor_calls=0;self.neighbor_filtered=0;self.neighbor_empty=0
        if state is not None:
            for key in ('score','weights','paused','bad','good','previous_update','visits'):
                setattr(self,key,np.asarray(state[key]).copy())
            if len(self.score)!=count:raise ValueError('Camera-confidence camera count changed')
            self.rounds=state['rounds'];self.rng.bit_generator.state=state['rng']
            for key in ('neighbor_calls','neighbor_filtered','neighbor_empty'):setattr(self,key,state.get(key,0))

    def state_dict(self):
        result={k:getattr(self,k).copy() for k in ('score','weights','paused','bad','good','previous_update','visits')}
        result.update(rounds=self.rounds,rng=self.rng.bit_generator.state,
            neighbor_calls=self.neighbor_calls,neighbor_filtered=self.neighbor_filtered,neighbor_empty=self.neighbor_empty)
        return result

    def select(self, original):
        if not self.rounds:
            self.visits[int(original)]+=1
            return int(original)
        selected=int(self.rng.choice(self.count,p=self.weights/self.weights.sum()))
        self.visits[selected]+=1
        return selected

    def neighbor(self, candidates):
        candidates=np.asarray(candidates,dtype=int)
        keep=candidates[(~self.paused[candidates])&(self.weights[candidates]>=self.config['ncc_min_weight'])]
        self.neighbor_calls+=1;self.neighbor_filtered+=len(candidates)-len(keep)
        if not len(keep):self.neighbor_empty+=1;return None
        p=self.weights[keep];return int(self.rng.choice(keep,p=p/p.sum()))

    def update(self, info, validation, before, after, initial):
        cfg=self.config;self.rounds+=1
        baseline,isolated_cost=validation['before'],validation['after']
        joint_cost=validation.get('joint_after',isolated_cost)
        # A shared extrinsic can improve both endpoints together while making
        # either endpoint alone look worse. Permit that coordinated update.
        # A camera is blamed only when both joint and isolated checks are bad.
        current=np.minimum(isolated_cost,joint_cost)
        supported=validation['groups']>=cfg['validation_min_groups']
        minimum=info['translation_min']
        positive=minimum[minimum>1e-10]
        threshold=max(.02,.25*np.median(positive)) if len(positive) else .02
        direction=np.clip(np.sqrt(minimum/threshold),0,1)
        support=(np.minimum(1,info['fit_groups']/16)*np.minimum(1,info['neighbors']/3)*
                 np.minimum(1,info['image_cells']/6))**(1/3)
        med=np.median(current[supported]) if supported.any() else 0.
        mad=1.4826*np.median(abs(current[supported]-med))+.1 if supported.any() else .1
        outlier=(current-med)/mad
        deterioration=current>baseline*(1+cfg['validation_relative_tolerance'])+cfg['validation_absolute_tolerance']
        agreement=np.exp(-np.maximum(0,current-med)/(3*mad))
        agreement*=np.exp(-np.maximum(0,current-baseline)/(baseline+.1))
        agreement=np.where(supported,agreement,.35)
        centers=np.linalg.inv(after)[:,:3,3];reference=np.linalg.inv(initial)[:,:3,3]
        update=centers-np.linalg.inv(before)[:,:3,3]
        correction=centers-reference
        rotation=Rotation.from_matrix(after[:,:3,:3]@initial[:,:3,:3].transpose(0,2,1)).as_rotvec()
        isolated=np.zeros(self.count)
        for i in range(self.count):
            near=np.arange(max(0,i-4),min(self.count,i+5));near=near[near!=i]
            if not len(near):continue
            isolated[i]=max(np.linalg.norm(correction[i]-np.median(correction[near],axis=0))/.20,
                np.linalg.norm(rotation[i]-np.median(rotation[near],axis=0))/np.deg2rad(2.))
        reversing=((update*self.previous_update).sum(1)<-.5*np.linalg.norm(update,axis=1)*np.linalg.norm(self.previous_update,axis=1))
        reversing &= (np.linalg.norm(update,axis=1)>.04)&(np.linalg.norm(self.previous_update,axis=1)>.04)
        raw=(support*np.maximum(.05,direction)*agreement)**(1/3)
        raw*=np.where(reversing&deterioration,.5,1.)
        abnormal=supported&((deterioration&(np.linalg.norm(update,axis=1)>.04))|
            ((outlier>3)&(current>1.5)&((direction<.4)|(isolated>1)))|
            ((direction<.1)&(isolated>1)&(current>=baseline*.95)))
        raw=np.where(abnormal,np.minimum(raw,.1),raw)
        self.score=cfg['ema']*self.score+(1-cfg['ema'])*raw
        self.bad=np.where(abnormal,self.bad+1,0)
        recovered=supported&(~abnormal)&(raw>.6)&(~deterioration)
        self.good=np.where(recovered,self.good+1,0)
        self.paused &= self.good<cfg['recovery_rounds']
        candidates=np.flatnonzero((self.bad>=cfg['bad_rounds'])|self.paused)
        severity=self.bad[candidates]+1-self.score[candidates]
        chosen=np.zeros(self.count,dtype=bool)
        maximum=max(1,int(self.count*cfg['max_paused_fraction']))
        denied=[]
        for i in candidates[np.argsort(-severity)]:
            start=i//cfg['temporal_group_size']*cfg['temporal_group_size']
            end=min(self.count,start+cfg['temporal_group_size'])
            if chosen.sum()>=maximum or (end-start-int(chosen[start:end].sum())<=cfg['min_active_per_group']):
                denied.append(int(i));continue
            chosen[i]=True
        self.paused=chosen
        self.weights=cfg['min_weight']+(1-cfg['min_weight'])*self.score**2
        self.weights[self.paused]=0
        previous_visits=self.visits.copy();self.visits[:]=0
        previous_neighbor=dict(calls=self.neighbor_calls,filtered=self.neighbor_filtered,empty=self.neighbor_empty)
        self.neighbor_calls=self.neighbor_filtered=self.neighbor_empty=0
        self.previous_update=update.copy()
        return dict(raw_score=raw,score=self.score.copy(),weight=self.weights.copy(),paused=self.paused.copy(),
            abnormal_evidence=abnormal,validation_supported=supported,validation_before=baseline,
            validation_after=current,validation_isolated_after=isolated_cost,validation_joint_after=joint_cost,
            validation_groups=validation['groups'],direction_score=direction,
            correction_neighbor_deviation=isolated,position_step_m=np.linalg.norm(update,axis=1),
            position_from_init_m=np.linalg.norm(correction,axis=1),previous_map_visits=previous_visits,
            neighbor_filter=previous_neighbor,coverage_guard_denied=denied,information_threshold=float(threshold),**info)
