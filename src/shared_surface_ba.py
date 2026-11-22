"""Camera/density BA on persistent LiDAR-supported voxel surface patches."""
import json
from time import perf_counter

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from src.corner_ray_pose import SH0RayField
from src.lidar_geometry import GeometryRayField
from src.shared_surface_field import SharedSurfaceField
from src.shared_surface_patch import choose_graph,SharedSurfacePhoto,patch_visibility
from src.shared_surface_solver import solve_shared_surface


@torch.no_grad()
def lidar_check(scene, model, ids):
    field=GeometryRayField(model,near=.02,far=40.)
    pkg=field.integrate(scene.origins[ids],scene.directions[ids],scene.ranges[ids],.15,surface=False)
    valid=pkg['hit_supported']
    value=2*torch.log1p(pkg['nll'][valid]/2)
    return float(value.mean()) if valid.any() else float('inf')


@torch.no_grad()
def visible_observations(model, poses, xyz, photo):
    field=GeometryRayField(model,near=.02,far=40.)
    center=np.linalg.inv(poses)[:,:3,3]
    origin=center[photo.camera]
    vector=xyz[photo.point]-origin
    distance=np.linalg.norm(vector,axis=1)
    direction=vector/np.maximum(1e-8,distance[:,None])
    device=photo.images.device
    supported=[]
    for begin in range(0,len(origin),2048):
        part=slice(begin,begin+2048)
        o,d,r=[torch.as_tensor(v[part],device=device,dtype=torch.float32) for v in (origin,direction,distance)]
        try:
            pkg=field.integrate(o,d,r,.10,surface=False)
        except ValueError as error:
            if not str(error).startswith('No LiDAR rays intersect'):raise
            supported.append(np.zeros(len(o),dtype=bool))
            continue
        supported.append((pkg['hit_supported']&(pkg['nll']<-np.log(.05))).cpu().numpy())
    return np.concatenate(supported)


@torch.no_grad()
def surface_update(scene, model, images, depths, poses, initial, iteration, *,
                   parameterization=None, train_ids=None, movable=None, optimize_geometry=True, steps=3):
    started=perf_counter();settings=scene.settings
    rng=np.random.default_rng(settings.seed+iteration+410001)
    graph=choose_graph(scene.surface_bank,images,depths,poses,scene.intrinsics,settings,rng,
                       train_ids=train_ids,movable=movable)
    patch_count=len(graph['bank_ids'])
    check=rng.choice(patch_count,max(1,int(.2*patch_count)),replace=False)
    fit_patch=~np.isin(np.arange(patch_count),check)
    ray_ids=scene.surface_bank.indices[graph['bank_ids']].ravel()
    check_patch=~fit_patch.copy()
    reference_ids=ray_ids.reshape(-1,5)
    reserved=np.unique(reference_ids[check_patch])
    # Overlapping neighboring patches must not reuse a held-out physical ray
    # as a fit observation. Excluded overlaps belong to neither photo split.
    fit_patch &= ~np.isin(reference_ids,reserved).any(1)
    device=images.device
    index=torch.as_tensor(ray_ids,device=device,dtype=torch.long)
    field=SharedSurfaceField(SH0RayField(model,near=.02,far=40.),scene.origins[index],scene.directions[index],
        scene.ranges[index],np.repeat(fit_patch,5),band=settings.surface_band)
    geometry=field.evaluate(field.initial)
    good=((geometry['first_hit_probability']>.05)&(geometry['variance']<.11**2)&
          (abs(geometry['depth']-field.measured.cpu().numpy())<settings.surface_band)).reshape(-1,5).all(1)
    # Field-derived samples can differ from raw returns, especially near image
    # borders. Recheck the graph on the actual shared surface, not raw XYZ.
    actual_visibility=patch_visibility(images,depths,poses,geometry['xyz'].reshape(-1,5,3),
        scene.surface_bank.normals[graph['bank_ids']],scene.intrinsics)
    keep=actual_visibility[graph['camera'],graph['patch']]
    templates=np.ones(len(keep),dtype=bool) if train_ids is None else np.isin(graph['camera'],train_ids)
    good &= np.bincount(graph['patch'][keep&templates],minlength=patch_count)>=settings.surface_min_views
    graph['camera'],graph['patch']=graph['camera'][keep],graph['patch'][keep]
    if int((good&fit_patch).sum())<24:
        raise ValueError('Insufficient concentrated LiDAR-supported surfaces')
    photo=SharedSurfacePhoto(images,poses,scene.intrinsics,graph,geometry['xyz'],.2,rng,
        template_views=train_ids,fit_patch=fit_patch,good_patch=good,check_patch=check_patch)
    refined,density,report=solve_shared_surface(poses,initial,field,photo,settings,
        parameterization=parameterization,movable=movable,optimize_geometry=optimize_geometry,
        steps=steps,rotation_sigma=.06 if optimize_geometry else .04,
        position_sigma=.20 if optimize_geometry else .16)
    current=report['geometry']
    original=field.initial.clone()
    selected_validation=np.setdiff1d(rng.choice(len(scene.ranges),min(4096,len(scene.ranges)),replace=False),ray_ids)[:1024]
    val_ids=torch.as_tensor(selected_validation,device=device,dtype=torch.long)
    before_lidar=lidar_check(scene,model,val_ids) if optimize_geometry else None
    before_visibility=visible_observations(model,poses,geometry['xyz'],photo)
    if optimize_geometry:model._geo_grid_pts.flatten()[field.active_ids]=torch.as_tensor(density,device=device,dtype=original.dtype)
    try:
        after_lidar=lidar_check(scene,model,val_ids) if optimize_geometry else None
        after_visibility=visible_observations(model,refined,current['xyz'],photo)
    finally:
        if optimize_geometry:model._geo_grid_pts.flatten()[field.active_ids]=original
    relevant=photo.fit|photo.check_patch[photo.patch]
    before=before_visibility&relevant
    retained=float(after_visibility[before].mean()) if before.any() else 0.
    accepted=bool(retained>=.90 and (not optimize_geometry or after_lidar<=before_lidar*1.02+.02))
    changed=field.commit(density) if accepted and optimize_geometry else 0
    if not accepted:refined=poses.copy()
    final_geometry=current if accepted else geometry
    final_validation=photo.validation(refined,final_geometry['xyz'])
    steps_taken=np.linalg.norm(np.linalg.inv(refined)[:,:3,3]-np.linalg.inv(poses)[:,:3,3],axis=1)
    counts=np.bincount(photo.camera[photo.fit&photo.query],minlength=len(poses))
    frame_ids=scene.train_ids if train_ids is None else np.arange(len(poses))
    eligible=np.arange(len(poses)) if movable is None else np.asarray(movable)
    detail=[]
    original=scene.initial[frame_ids]
    absolute_change=np.linalg.norm(np.linalg.inv(refined)[:,:3,3]-np.linalg.inv(original)[:,:3,3],axis=1)
    rotation=np.rad2deg(Rotation.from_matrix(refined[:,:3,:3]@original[:,:3,:3].transpose(0,2,1)).magnitude())
    event_step=iteration if optimize_geometry else scene.steps
    phase='train' if optimize_geometry else 'heldout'
    for i in range(len(poses)):
        detail.append(dict(frame=int(frame_ids[i]),fit_samples=int(counts[i]),
            position_step_m=float(steps_taken[i]),validation_before=float(photo.base_validation['cost'][i]),
            validation_after=float(final_validation['cost'][i]),validation_samples=int(final_validation['count'][i]),
            position_from_init_m=float(absolute_change[i]),rotation_from_init_deg=float(rotation[i])))
    record=dict(step=event_step,phase=phase,backend='shared-surface',accepted=accepted,history=report['history'],
        proposed_patches=patch_count,fit_patches=int(photo.fit_patch.sum()),validation_patches=int(photo.check_patch.sum()),
        fit_observations=int((photo.fit&photo.query).sum()),supported_cameras=int((counts[eligible]>0).sum()),
        unsupported_frames=[int(frame_ids[i]) for i in eligible[counts[eligible]==0]],
        active_vertices=len(field.active_ids),changed_vertices=changed,
        lidar_validation_before=before_lidar,lidar_validation_after=after_lidar,
        retained_visibility=retained,visibility_support=float(before_visibility[relevant].mean()),
        median_camera_update_m=float(np.median(steps_taken[eligible])),seconds=perf_counter()-started,
        field_signature=str(model.signature),patch_bank_ids=graph['bank_ids'].tolist())
    with (scene.output/'shared_surface_frames.jsonl').open('a') as stream:
        stream.write(json.dumps(dict(step=event_step,phase=phase,frames=detail),allow_nan=False)+'\n')
    with (scene.output/'shared_surface_updates.jsonl').open('a') as stream:
        stream.write(json.dumps(record,allow_nan=False)+'\n')
    return refined,record


@torch.no_grad()
def localize_shared_surface(scene, model):
    from src.dataloader.pose_inputs import interpolate_heldout_poses
    from src.geosvr_ba import depth_and_background,set_camera_pose
    from src.shared_svraster_ba import grayscale_images
    times=[f['timestamp'] for f in scene.meta['frames']]
    poses=scene.poses.copy()
    poses[scene.test_ids]=interpolate_heldout_poses(scene.initial,scene.poses,times,scene.train_ids,scene.test_ids)
    reference=poses.copy()
    gray=grayscale_images(scene.all_cameras)
    depths=torch.empty_like(gray)
    for i,camera in enumerate(scene.all_cameras):
        set_camera_pose(camera,poses[i]);depths[i]=depth_and_background(model,camera)[0]
    records=[]
    for round_index in range(scene.settings.heldout_rounds):
        for i in scene.test_ids:
            set_camera_pose(scene.all_cameras[i],poses[i]);depths[i]=depth_and_background(model,scene.all_cameras[i])[0]
        try:
            refined,record=surface_update(scene,model,gray,depths,poses,reference,
                1000000+round_index,train_ids=scene.train_ids,movable=scene.test_ids,
                optimize_geometry=False,steps=4)
            poses=refined
        except ValueError as error:
            if not str(error).startswith(('Insufficient shared','Insufficient concentrated','No LiDAR-supported')):raise
            record=dict(round=round_index+1,skipped=str(error))
        records.append(record)
        print('[SHARED SURFACE HELDOUT]',{k:v for k,v in record.items() if k!='patch_bank_ids'},flush=True)
    np.testing.assert_array_equal(poses[scene.train_ids],scene.poses[scene.train_ids])
    return poses,dict(rounds=records,backend='shared-surface',field_frozen=True,
        training_cameras_frozen=True,shared_extrinsic_frozen=True,
        appearance_templates='Training RGB only; heldout images never change templates or density',
        requested_rounds=scene.settings.heldout_rounds,lm_steps_per_round=4)
