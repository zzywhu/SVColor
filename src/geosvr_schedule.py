"""Pose-aware scheduling, independent of the renderer and optimization losses."""
from dataclasses import dataclass,field

import numpy as np


def desired_sh_degree(iteration,warmup,ramp,maximum):
    """None preserves native SH policy; delayed bands retain the same final capacity."""
    if warmup<=0:
        return None
    if ramp<=0:
        raise ValueError('SH ramp must be positive')
    return 0 if iteration<warmup else min(maximum,1+(iteration-warmup)//ramp)


@dataclass
class CoupledSchedule:
    budget: int
    cameras: int
    pose_start: int = 1000
    pose_every: int = 500
    polish: int = 3000
    enabled: bool = True
    recovery: str = 'coverage'
    stable_rounds: int = 0
    recovery_until: int = 0
    pending_prune: bool = False
    pending_subdivide: bool = False
    last_pose: int = 0
    last_motion: int = 0
    lr_decayed: bool = False
    seen_views: set = field(default_factory=set,repr=False)

    def __post_init__(self):
        if min(self.budget,self.cameras,self.pose_start,self.pose_every,self.polish)<=0:
            raise ValueError('Schedule counts must be positive')
        if self.recovery not in ('coverage','steps','none'):
            raise ValueError('Expected coverage, steps or none for map recovery')
        self.next_pose = self.pose_start
        self.pose_until = max(self.pose_start,self.budget-self.polish)
        self.structure_until = self.budget-max(1500,self.polish//2)

    def pose_due(self,iteration):
        return self.enabled and self.next_pose<=iteration<=self.pose_until and self.recovered(iteration)

    def observe_camera(self,camera):
        self.seen_views.add(int(camera))

    def recovered(self,iteration):
        if self.recovery=='none':
            return True
        return iteration>=self.recovery_until and (
            self.recovery=='steps' or self.last_pose==0 or len(self.seen_views)>=self.cameras)

    def after_pose(self,iteration,motion,changed):
        self.last_pose = iteration
        well_supported = motion.get('supported_cameras',0)>=.8*self.cameras and motion.get('accepted_steps',0)>0
        stable = well_supported and motion.get('median_px',np.inf)<.2 and motion.get('p90_px',np.inf)<.5
        self.stable_rounds = self.stable_rounds+1 if stable else 0
        if changed:
            self.recovery_until = iteration+(0 if self.recovery=='none' else self.cameras)
            self.seen_views.clear()
            if not stable:
                self.last_motion = iteration
        interval=max(self.pose_every,self.cameras+100)
        self.next_pose = iteration+(max(1500,interval) if self.stable_rounds>=3 else interval)
        return dict(stable_rounds=self.stable_rounds,recovery_until=self.recovery_until,
                    next_pose=self.next_pose,pose_until=self.pose_until,**motion)

    def adaptation(self,iteration,prune,subdivide):
        self.pending_prune |= bool(prune)
        self.pending_subdivide |= bool(subdivide)
        # After bootstrap, a pending structural update takes precedence over an
        # overdue BA, otherwise short BA intervals can starve adaptation forever.
        ready = self.recovered(iteration) and iteration<=self.structure_until
        ready &= not (self.last_pose==0 and self.pose_due(iteration))
        if not ready:
            return False,False
        flags = self.pending_prune,self.pending_subdivide
        self.pending_prune=self.pending_subdivide=False
        if any(flags):
            self.next_pose=max(self.next_pose,iteration+100)
        return flags

    def decay_due(self,iteration):
        # Native drop is disabled. Delay it until after recovery and a sustained
        # stable-pose window; reaching the budget tail is recorded as a fallback.
        return (not self.lr_decayed and iteration>=self.budget-1000 and
                self.recovered(iteration) and iteration-self.last_motion>=2000)


def projected_motion(before,after,points,camera_ids,intrinsics):
    """Report actual six-DOF update magnitude in image pixels on fixed world points."""
    ids = np.asarray(camera_ids,dtype=int)
    points = np.asarray(points)
    images = []
    for poses in (before,after):
        q = (poses[ids,:3,:3]@points[...,None]).squeeze(-1)+poses[ids,:3,3]
        images.append(q[:,:2]/q[:,2:].clip(1e-6)*np.diag(intrinsics)[:2]+intrinsics[:2,2])
    motion = np.linalg.norm(images[1]-images[0],axis=1)
    finite = np.isfinite(motion)
    if not finite.any():
        return dict(supported_cameras=0)
    return dict(supported_cameras=int(len(np.unique(ids[finite]))),median_px=float(np.median(motion[finite])),
                p90_px=float(np.quantile(motion[finite],.9)))
