"""Planned-camera BA and native full-image RGB acceptance, without admission gates.

    Adapts SpaRV VI-C's look-ahead/rollback idea to the existing shared-E gray BA.
    Does not reproduce its focal optimizer, ray marcher or photometric optimizer.
"""
import numpy as np
import torch


def lookahead_set(order, iteration, every, final_iteration, pose_until):
    """At END of step t, plan exactly native map steps t+1..end (1-based)."""
    if every<1 or iteration<0 or iteration>final_iteration or len(order)<final_iteration:
        raise ValueError('Invalid look-ahead camera schedule')
    end=final_iteration if iteration>=pose_until else min(iteration+every,final_iteration)
    sequence=np.asarray(order[iteration:end],dtype=int)
    active,counts=np.unique(sequence,return_counts=True)
    return active,counts,(iteration+1,end)


def accept_rgb_updates(before,candidate,active,loss_before,loss_after):
    """Strict per-camera RGB decrease; rejected cameras keep their old poses."""
    active=np.asarray(active,dtype=int);loss_before=np.asarray(loss_before);loss_after=np.asarray(loss_after)
    if len(active)!=len(loss_before) or loss_before.shape!=loss_after.shape:
        raise ValueError('RGB losses do not match the active set')
    changed=abs(candidate[active]-before[active]).max(axis=(1,2))>1e-12
    accepted=changed&np.isfinite(loss_before)&np.isfinite(loss_after)&(loss_after<loss_before)
    result=before.copy();result[active[accepted]]=candidate[active[accepted]]
    rows=[dict(camera=int(i),before=float(a) if np.isfinite(a) else None,
               candidate=float(b) if np.isfinite(b) else None,accepted=bool(ok),changed=bool(change))
          for i,a,b,ok,change in zip(active,loss_before,loss_after,accepted,changed)]
    return result,rows


def verify_planned_visits(plan,train_ids,actual,iteration):
    if plan is None:return None
    if plan['interval'][1]!=iteration:raise RuntimeError('Look-ahead interval does not end at this BA')
    lookup={int(frame):i for i,frame in enumerate(train_ids)}
    expected=np.zeros(len(train_ids),dtype=int)
    for frame,count in zip(plan['frames'],plan['scheduled_visits']):expected[lookup[frame]]=count
    if not np.array_equal(expected,actual):raise RuntimeError('Actual map sampling differs from the look-ahead plan')
    return dict(interval=plan['interval'],cameras=len(plan['frames']),map_steps=int(expected.sum()),matched=True)


@torch.no_grad()
def rgb_loss(prediction,target,ssim_weight):
    # Same native fused SSIM implementation used by GeoSVR; no augmentation,
    # subsampling, exposure fitting, geometry terms or pose priors in acceptance.
    from src.utils.loss_utils import fast_ssim_loss
    target=target.to(prediction)
    return (1-ssim_weight)*(prediction-target).square().mean()+ssim_weight*fast_ssim_loss(prediction,target)


@torch.no_grad()
def rendered_rgb_losses(model,cameras,poses,active,ssim_weight):
    from copy import copy
    from src.geosvr_ba import set_camera_pose
    losses=[]
    for i in active:
        camera=copy(cameras[i]);set_camera_pose(camera,poses[i])
        prediction=model.render(camera,ss=1.)['color']
        losses.append(float(rgb_loss(prediction,camera.image,ssim_weight)))
    return np.asarray(losses)
