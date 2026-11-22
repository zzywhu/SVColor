"""Sparse joint LM for camera poses, live corner densities and patch appearance.

Appearance values are temporary multi-view nuisance variables, never a second
radiance map. All cameras observing a surface sample share its geometry and
appearance columns in the same normal equations.
"""
import numpy as np
from scipy.sparse import coo_matrix,diags,hstack,vstack
from scipy.sparse.linalg import lsmr
from scipy.spatial.transform import Rotation

from src.pose_solver import left_increment
from src.pose_safeguards import inverse_left_jacobian,robust_cost
from src.shared_surface_patch import sample_images


def solve_shared_surface(poses, reference, field, photo, settings, *, parameterization=None,
                         movable=None, optimize_geometry=True, steps=3, rotation_sigma=.06, position_sigma=.20):
    cameras=len(poses)
    movable=np.arange(cameras) if movable is None else np.asarray(movable)
    camera_columns=(6*movable[:,None]+np.arange(6)).ravel()
    if parameterization is not None and len(movable)!=cameras:
        raise ValueError('Shared extrinsic must stay frozen for query-only localization')
    fit=np.flatnonzero(photo.fit&photo.query)
    if len(fit)<100:raise ValueError('Insufficient shared surface observations')
    fit_points=np.flatnonzero(np.repeat(photo.fit_patch,5))
    point_slot=np.full(photo.points,-1,dtype=int);point_slot[fit_points]=np.arange(len(fit_points))
    density=field.initial.cpu().numpy().astype(float)
    original_density=density.copy()
    density_sigma=settings.surface_density_fraction*np.maximum(1.,abs(density))
    appearance=photo.appearance.copy()
    reference_centers=np.linalg.inv(reference)[:,:3,3]
    geometry_count=len(density) if optimize_geometry else 0
    appearance_count=len(fit_points) if photo.template.all() else 0
    camera_count=len(camera_columns)
    dimensions=camera_count+geometry_count+appearance_count
    direction=field.directions.cpu().numpy()
    measured=field.measured.cpu().numpy()
    initial_validation=photo.base_validation
    supported=initial_validation['count']>=15

    def prior(p):
        phi=Rotation.from_matrix(p[:,:3,:3]@reference[:,:3,:3].transpose(0,2,1)).as_rotvec()
        center=np.linalg.inv(p)[:,:3,3]
        residual=np.column_stack((phi/rotation_sigma,(center-reference_centers)/position_sigma)).ravel()
        blocks=np.zeros((cameras,6,6))
        for i in range(cameras):blocks[i,:3,:3]=inverse_left_jacobian(phi[i])/rotation_sigma
        blocks[:,3:,3:]=-p[:,:3,:3].transpose(0,2,1)/position_sigma
        rows=np.broadcast_to(np.arange(cameras*6).reshape(cameras,6,1),blocks.shape).ravel()
        cols=np.broadcast_to(np.arange(cameras*6).reshape(cameras,1,6),blocks.shape).ravel()
        matrix=coo_matrix((blocks.ravel(),(rows,cols)),shape=(6*cameras,6*cameras)).tocsr()
        return residual,matrix

    def objective(p,f,a,geometry=None):
        geometry=field.evaluate(f) if geometry is None else geometry
        data=photo.sample(p,geometry['xyz'],a)
        residual=data['residual'][fit]
        if not np.isfinite(residual).all():return np.inf,geometry
        value=float(robust_cost(residual).sum())
        pose_res,_=prior(p);value+=float(pose_res@pose_res)
        if optimize_geometry:
            depth=(geometry['depth'][fit_points]-measured[fit_points])/settings.surface_range_sigma
            value+=float(robust_cost(depth).sum()+settings.surface_nll_weight*geometry['nll'][fit_points].sum())
            value+=float(np.sum(((f-original_density)/density_sigma)**2))
        return value,geometry

    loss,current=objective(poses,density,appearance)
    if not np.isfinite(loss):raise ValueError('Nonfinite initial shared surface objective')
    history=[];damping=.001
    for iteration in range(steps):
        geometry=field.evaluate(density,jacobian=optimize_geometry)
        data=photo.sample(poses,geometry['xyz'],appearance,jacobian=True)
        residual=data['residual'][fit]
        weight=(1+(residual/2)**2)**(-.25)
        rows=np.repeat(np.arange(len(fit)),6)
        cols=(photo.camera[fit,None]*6+np.arange(6)).ravel()
        camera_jac=coo_matrix(((data['camera_jac'][fit]*photo.scale[fit,None]).ravel(),(rows,cols)),
                             shape=(len(fit),6*cameras)).tocsr()
        mapping=parameterization.tangent_map(poses) if parameterization is not None else None
        camera_jac=camera_jac@mapping if mapping is not None else camera_jac[:,camera_columns]
        parts=[camera_jac]
        if optimize_geometry:
            spatial=(data['world_gradient'][fit]*direction[photo.point[fit]]).sum(1)*photo.scale[fit]
            parts.append(geometry['depth_jac'][photo.point[fit]].multiply(spatial[:,None]))
        if appearance_count:
            parts.append(coo_matrix((-photo.scale[fit],(np.arange(len(fit)),point_slot[photo.point[fit]])),
                                     shape=(len(fit),appearance_count)).tocsr())
        matrices=[hstack(parts,format='csr').multiply(weight[:,None])]
        residuals=[residual*weight]
        pose_res,pose_jac=prior(poses)
        pose_jac=pose_jac@mapping if mapping is not None else pose_jac[:,camera_columns]
        matrices.append(hstack((pose_jac,coo_matrix((len(pose_res),geometry_count+appearance_count))),format='csr'))
        residuals.append(pose_res)
        if optimize_geometry:
            depth=(geometry['depth'][fit_points]-measured[fit_points])/settings.surface_range_sigma
            depth_weight=(1+(depth/2)**2)**(-.25)
            depth_jac=geometry['depth_jac'][fit_points]/settings.surface_range_sigma
            nll=np.maximum(geometry['nll'][fit_points],1e-9)
            nll_res=np.sqrt(settings.surface_nll_weight*nll)
            nll_jac=geometry['nll_jac'][fit_points].multiply((.5*np.sqrt(settings.surface_nll_weight/nll))[:,None])
            for r,j in ((depth*depth_weight,depth_jac.multiply(depth_weight[:,None])),(nll_res,nll_jac),
                        ((density-original_density)/density_sigma,diags(1/density_sigma))):
                matrices.append(hstack((coo_matrix((len(r),camera_count)),j,
                                       coo_matrix((len(r),appearance_count))),format='csr'))
                residuals.append(r)
        matrix=vstack(matrices,format='csr');res=np.concatenate(residuals)
        scale=np.sqrt(np.asarray(matrix.power(2).sum(0)).ravel()).clip(1e-6)
        update=lsmr(matrix.multiply(1/scale).tocsr(),-res,damp=damping,
                    atol=1e-5,btol=1e-5,maxiter=120)[0]/scale
        dc=np.zeros((cameras,6))
        dc[movable]=(mapping@update[:camera_count]).reshape(-1,6) if mapping is not None else update[:camera_count].reshape(-1,6)
        df=update[camera_count:camera_count+geometry_count]
        da=update[camera_count+geometry_count:]
        bound=max(1.,float(np.max(np.linalg.norm(dc[:,:3],axis=1)/np.deg2rad(.5))),
                  float(np.max(np.linalg.norm(dc[:,3:],axis=1)/.08)))
        if geometry_count:bound=max(bound,float(np.max(abs(df)/(.15*np.maximum(1.,abs(original_density))))))
        if appearance_count:bound=max(bound,float(np.max(abs(da))/.1))
        slope=float(res@(matrix@update))/bound
        dc/=bound;df/=bound;da/=bound
        accepted=False;bad_frames=[];rolled_back=set()
        trials=[]
        for fraction in (1.,.5,.25,.125):
            if parameterization is not None:trial_pose=parameterization.retract(poses,dc*fraction)
            else:
                trial_pose=poses.copy()
                for i in movable:trial_pose[i]=left_increment(poses[i],dc[i]*fraction)
            trial_density=density+df*fraction if geometry_count else density
            trial_appearance=appearance.copy()
            if appearance_count:trial_appearance[fit_points]+=da*fraction
            cost,trial_geometry=objective(trial_pose,trial_density,trial_appearance)
            trials.append(dict(fraction=fraction,loss=float(cost) if np.isfinite(cost) else None))
            # One image-border crossing must not veto every other camera.
            # Revert only cameras whose fit projections became invalid. If
            # live geometry alone causes it, backtrack the shared step.
            if not np.isfinite(cost):
                projected=photo.sample(trial_pose,trial_geometry['xyz'],trial_appearance)
                invalid=np.unique(photo.camera[fit[~projected['valid'][fit]]])
                reset=invalid[np.isin(invalid,movable)]
                changed=abs(trial_pose[reset]-poses[reset]).max(axis=(1,2))>1e-12
                reset=reset[changed]
                trial_pose[reset]=poses[reset]
                rolled_back.update(reset.tolist())
                trials[-1]['projection_rolled_back_cameras']=reset.tolist()
                cost,_=objective(trial_pose,trial_density,trial_appearance,trial_geometry)
                trials[-1]['loss_after_projection_rollback']=float(cost) if np.isfinite(cost) else None
            if not cost<loss:continue
            limit=initial_validation['cost']*1.05+.02
            for _ in range(cameras+1):
                check=photo.validation(trial_pose,trial_geometry['xyz'])
                bad=np.flatnonzero(supported&(check['cost']>limit)&np.isin(np.arange(cameras),movable))
                if not len(bad):break
                changed=(abs(trial_pose[bad]-poses[bad]).max(axis=(1,2))>1e-12)
                if not changed.any():break  # Shared geometry itself fails: shrink the entire step.
                reset=bad[changed]
                trial_pose[reset]=poses[reset]
                rolled_back.update(reset.tolist())
            bad_frames=bad.tolist()
            if len(bad):continue
            cost,_=objective(trial_pose,trial_density,trial_appearance,trial_geometry)
            trials[-1]['loss_after_camera_rollback']=float(cost) if np.isfinite(cost) else None
            if not cost<loss:continue
            poses,density,appearance=trial_pose,trial_density,trial_appearance
            loss,current=cost,trial_geometry
            accepted=True;damping=max(1e-5,damping/2);break
        if not accepted:damping*=10
        history.append(dict(step=iteration+1,loss=float(loss),accepted=accepted,
            rejected_validation_cameras=bad_frames,geometry_variables=geometry_count,
            validation_rolled_back_cameras=sorted(rolled_back),
            appearance_variables=appearance_count,fit_observations=len(fit)))
        history[-1].update(predicted_slope=slope,trials=trials)
    return poses,density,dict(history=history,loss=float(loss),geometry=current,
        validation_before=initial_validation,validation_after=photo.validation(poses,current['xyz']),
        fitted_appearance=appearance,dimensions=dimensions)
