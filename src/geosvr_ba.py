"""Native GeoSVR reconstruction with LiDAR factors and per-camera pose BA."""
from dataclasses import dataclass
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch

from src.corner_ray_pose import SH0RayField
from src.dataloader.lidar_rays import load_lidar_rays
from src.dataloader.pose_inputs import write_camera_table
from src.lidar_geometry import EpochRaySampler, GeometryRayField
from src.pose_solver import solve_pose_system
from src.sh_pose_photo import SHPosePhoto
from src.shared_svraster_ba import grayscale_images, RenderedSurface, localize_heldout_cameras, write_training_preview
from src.surface_patch_pose import SurfacePatchPhoto
from src.geosvr_camera import configure_geometry_camera, pose_intrinsics


@dataclass(frozen=True)
class GeoBASettings:
    schedule: str = 'legacy'
    map_recovery: str = 'coverage'
    prune_confirmations: int = 2
    sh_warmup: int = 0
    sh_ramp: int = 1000
    map_lr_decay: float | None = None
    lidar_weight: float = .002
    lidar_batch: int = 1024
    lidar_band: float = .15
    pose_enabled: bool = True
    pose_start: int = 4000
    pose_every: int = 1500
    pose_steps: int = 3
    pose_stop_margin: int = 500
    heldout_rounds: int = 4
    pose_parameterization: str = 'camera'
    time_shift_bound: float = 1.
    time_step_bound: float = .1
    pose_safeguard: str = 'off'
    relative_position_sigma: float = .05
    relative_rotation_sigma: float = .017453292519943295
    validation_fraction: float = .2
    validation_relative_tolerance: float = .05
    validation_absolute_tolerance: float = .02
    validation_min_patches: int = 6
    photo_reference_samples: int = 128
    pose_backend: str = 'pairwise'
    pose_photo: str = 'gray'
    camera_confidence: str = 'off'
    pose_update_policy: str = 'baseline'
    ba_sampling: str = 'baseline'
    ncc_radius: int = 3
    ncc_sigma: float = .2
    surface_patches: int = 768
    surface_proposals: int = 2048
    surface_max_views: int = 12
    surface_min_views: int = 3
    surface_band: float = .15
    surface_range_sigma: float = .05
    surface_density_fraction: float = .2
    surface_nll_weight: float = 1.
    sh_weight: float = .25
    patch_centers: int = 128
    patch_per_pair: int = 24
    seed: int = 3721


def set_camera_pose(camera, pose):
    """Synchronize rasterization and every cached PGSR/GeoSVR camera transform."""
    w2c = torch.as_tensor(pose, dtype=torch.float32, device=camera.w2c.device).contiguous()
    c2w = torch.linalg.inv(w2c).contiguous()
    camera.w2c, camera.c2w = w2c, c2w
    camera.R = w2c[:3, :3].T.cpu().numpy().copy()
    camera.T = w2c[:3, 3].cpu().numpy().copy()
    camera.world_view_transform = w2c.T.contiguous()
    camera.camera_center = c2w[:3, 3].contiguous()


def refresh_neighbors(cameras):
    """Refresh the original official distance/angle neighborhood rule after BA."""
    center = torch.stack([camera.camera_center for camera in cameras])
    directions = torch.stack([camera.c2w[:3, 2] for camera in cameras])
    distance = torch.cdist(center, center).cpu().numpy()
    cosine = torch.nn.functional.normalize(directions, dim=1) @ torch.nn.functional.normalize(directions, dim=1).T
    angle = torch.rad2deg(cosine.clamp(-1, 1).acos()).cpu().numpy()
    count = 8
    for index, camera in enumerate(cameras):
        order = np.lexsort((angle[index], distance[index]))
        candidates = order[(angle[index, order] < 30) & (distance[index, order] > .01) & (distance[index, order] < 1.5)]
        count = min(count, len(candidates))  # Preserve upstream's running neighbor cap.
        camera.nearest_id = candidates[:count].tolist()
        camera.nearest_names = [cameras[j].image_name for j in camera.nearest_id]


@torch.no_grad()
def depth_and_background(model, camera):
    package = model.render(camera, ss=1., output_depth=True, output_T=True)
    alpha = 1-package['T'][0]
    median = package['depth'][2]
    mean = package['depth'][0]/alpha.clamp_min(1e-6)
    valid = (alpha > .85) & (median > .5) & (median < 30)
    valid &= (mean-median).abs() < .12+.025*median
    if model.white_background:
        background = median.new_ones(3)
    elif model.black_background:
        background = median.new_zeros(3)
    else:
        # Official C + T * mean(C), using raw output before clipping.
        background = package['raw_color'].mean((1, 2))/(1+package['raw_T'].mean())
    return torch.where(valid, median, 0.), background


class GeoSVColor:
    @classmethod
    def from_file(cls, path):
        record = json.loads(Path(path).read_text())
        return cls(record)

    def __init__(self, record):
        self.meta = record['metadata']
        self.output = Path(record['output'])
        self.steps = record['steps']
        self.schedule_budget = record.get('schedule_budget',self.steps)
        self.settings = GeoBASettings(**record['settings'])
        self.resume_state=(torch.load(record['resume_state'],map_location='cpu',weights_only=False)
                           if record.get('resume_state') else None)
        self.resume_prefix_start=record.get('resume_prefix_start',0)
        self.restore_overrides=record.get('restore_overrides',{})
        if set(self.restore_overrides)-{'map_lr_decay'}:raise ValueError('Unsupported continuation policy override')
        self.initial = np.asarray([frame['w2c'] for frame in self.meta['frames']])
        self.poses = self.initial.copy()
        self.field = None
        self.intrinsics = pose_intrinsics(self.meta)

    def initialize(self, pack):
        self.train = list(pack.get_train_cameras())
        self.test = list(pack.get_test_cameras())
        indices = {Path(frame['image']).stem:i for i,frame in enumerate(self.meta['frames'])}
        self.train_ids = np.asarray([indices[c.image_name] for c in self.train])
        self.test_ids = np.asarray([indices[c.image_name] for c in self.test])
        self.all_cameras = [None]*len(indices)
        self.pose_parameterization = None
        if self.settings.pose_parameterization=='extrinsic-body':
            import yaml
            from scipy.spatial.transform import Rotation
            from src.pose_parameterization import ExtrinsicBodyPoses
            calibration=yaml.safe_load(Path(self.meta['calibration_source']).read_text())['extrin_calib']
            extrinsic=np.eye(4)
            extrinsic[:3,:3]=Rotation.from_matrix(np.asarray(calibration['Rcl']).reshape(3,3)).as_matrix()
            extrinsic[:3,3]=calibration['Pcl']
            self.pose_parameterization=ExtrinsicBodyPoses(self.initial[self.train_ids],extrinsic)
        elif self.settings.pose_parameterization=='extrinsic-time':
            import yaml
            from scipy.spatial.transform import Rotation
            from src.dataloader.reader_easycolor import read_trajectory
            from src.trajectory_time_pose import FixedTrajectory, ExtrinsicTimePoses
            calibration=yaml.safe_load(Path(self.meta['calibration_source']).read_text())['extrin_calib']
            extrinsic=np.eye(4)
            extrinsic[:3,:3]=Rotation.from_matrix(np.asarray(calibration['Rcl']).reshape(3,3)).as_matrix()
            extrinsic[:3,3]=calibration['Pcl']
            body_from_lidar=np.eye(4)
            body_from_lidar[:3,:3]=Rotation.from_matrix(np.asarray(calibration.get('extrinsic_R',np.eye(3))).reshape(3,3)).as_matrix()
            body_from_lidar[:3,3]=calibration.get('extrinsic_T',[0,0,0])
            times,trajectory=read_trajectory(Path(self.meta['source'])/'lidar_poses.txt')
            self.pose_parameterization=ExtrinsicTimePoses(FixedTrajectory(times,trajectory,body_from_lidar),
                [f['timestamp'] for f in self.meta['frames']],extrinsic,self.train_ids,
                self.settings.time_shift_bound,self.settings.time_step_bound)
            generated=self.pose_parameterization.compose()
            if not np.allclose(generated,self.initial,atol=3e-5,rtol=0):
                raise ValueError('extrinsic-time requires raw LiDAR-associated pose_init, not independently refined camera poses')
            self.poses=generated
        elif self.settings.pose_parameterization!='camera':
            raise ValueError('Unknown camera-pose parameterization')
        for camera in self.train+self.test:
            configure_geometry_camera(camera, self.meta)
            index = indices[camera.image_name]
            self.all_cameras[index] = camera
            np.testing.assert_allclose(camera.w2c.cpu().numpy(), self.initial[index], atol=2e-5, rtol=0)
            if self.settings.pose_parameterization=='extrinsic-time':
                set_camera_pose(camera,self.poses[index])
        self.schedule = None
        if self.settings.schedule=='coupled':
            from src.geosvr_schedule import CoupledSchedule
            self.schedule = CoupledSchedule(self.schedule_budget,len(self.train),self.settings.pose_start,
                self.settings.pose_every,self.settings.pose_stop_margin,self.settings.pose_enabled,
                recovery=self.settings.map_recovery)
        if self.settings.lidar_weight:
            measured = load_lidar_rays(self.meta, None, seed=self.settings.seed)
            self.origins, self.directions, self.ranges = [torch.from_numpy(v).cuda() for v in
                (measured.origins, measured.directions, measured.ranges)]
            self.sampler = EpochRaySampler(len(measured.ranges), seed=self.settings.seed)
            print(f'[SVCOLOR] full LiDAR pool {len(measured.ranges)} rays from {len(measured.scan_names)} training scans', flush=True)
            if self.settings.ba_sampling=='lidar-supported':
                from src.lidar_ba_sampling import LiDARSupportBank
                self.sampling_bank=LiDARSupportBank(measured)
                if self.resume_state is not None and self.resume_state.get('lidar_sampling_bank_identity')!=self.sampling_bank.identity:
                    raise ValueError('LiDAR BA sampling bank differs from its checkpoint')
                if self.resume_state is not None and self.resume_state.get('lidar_sampling_policy')!=self.sampling_bank.config:
                    raise ValueError('LiDAR BA sampling policy changed; start a fresh run instead of exact resume')
                (self.output/'lidar_sampling_bank.json').write_text(json.dumps(self.sampling_bank.report,indent=2)+'\n')
                print('[LIDAR BA BANK]',self.sampling_bank.report,flush=True)
            if self.settings.pose_backend=='shared-surface':
                from src.shared_surface_patch import SurfacePatchBank
                saved=self.resume_state.get('surface_patch_bank') if self.resume_state is not None else None
                self.surface_bank=SurfacePatchBank(measured,seed=self.settings.seed,state=saved)
                print(f'[SHARED SURFACE BANK] {len(self.surface_bank.indices)} patches, physical LiDAR fixed',flush=True)
        self.camera_confidence=None
        if self.settings.camera_confidence=='adaptive':
            from src.camera_confidence import CameraConfidence
            saved=self.resume_state.get('camera_confidence') if self.resume_state is not None else None
            if self.resume_state is not None and saved is None:
                raise ValueError('Missing camera-confidence state in exact continuation')
            self.camera_confidence=CameraConfidence(len(self.train_ids),self.settings.seed,saved)
        elif self.settings.camera_confidence=='hard':
            from src.hard_camera_filter import HardCameraFilter
            saved=self.resume_state.get('camera_confidence') if self.resume_state is not None else None
            if self.resume_state is not None and saved is None:raise ValueError('Missing hard-filter state in continuation')
            self.camera_confidence=HardCameraFilter(len(self.train_ids),self.settings.seed,saved)
        visualization=self.resume_state.get('map_camera_selection',{}) if self.resume_state is not None else {}
        self.map_view_visits=np.asarray(visualization.get('visits',np.zeros(len(self.train_ids),dtype=int))).copy()
        self.last_map_selection=np.asarray(visualization.get('selection',[]),dtype=int)
        self.last_map_interval=tuple(visualization.get('interval',(0,0)))
        self.last_map_ba_step=visualization.get('last_ba_step',self.resume_state['iteration'] if self.resume_state is not None else 0)
        self.lookahead_preview=(self.resume_state.get('lookahead_preview') if self.resume_state is not None else None)
        self.save_poses()

    def bind_model(self, model):
        model.n_samp_per_vox = dict(triinterp1=1, triinterp3=3, triinterp=2)[model.vox_geo_mode]

    def select_map_camera(self, iteration, original):
        selected=original if self.camera_confidence is None else self.camera_confidence.select(original)
        self.map_view_visits[int(selected)]+=1
        return selected

    def select_map_neighbor(self, camera, cameras, original):
        if self.camera_confidence is None or not self.camera_confidence.rounds:return original
        index=self.camera_confidence.neighbor(camera.nearest_id)
        return None if index is None else cameras[index]

    def assess_camera_confidence(self, patch, check, before, after, iteration):
        from src.camera_confidence import patch_information,independent_validation
        info=patch_information(patch,after,self.intrinsics)
        validation=independent_validation(check,before,after,self.intrinsics)
        data=self.camera_confidence.update(info,validation,before,after,self.initial[self.train_ids])
        frames=[]
        for local,frame in enumerate(self.train_ids):
            row=dict(frame=int(frame))
            for key,value in data.items():
                if isinstance(value,np.ndarray) and len(value)==len(self.train_ids):row[key]=value[local].item()
            frames.append(row)
        paused=self.train_ids[self.camera_confidence.paused].tolist()
        summary=dict(round=self.camera_confidence.rounds,paused_frames=paused,
            active_cameras=int((self.camera_confidence.weights>0).sum()),
            median_weight=float(np.median(self.camera_confidence.weights)),
            min_active_weight=float(self.camera_confidence.weights[self.camera_confidence.weights>0].min()),
            validation_supported=int(data['validation_supported'].sum()),
            independent_check_patches=0 if check is None else check.patch_count,
            neighbor_filter=data['neighbor_filter'],
            coverage_guard_denied_frames=self.train_ids[data['coverage_guard_denied']].tolist(),
            information_threshold=data['information_threshold'])
        record=dict(step=iteration,config=self.camera_confidence.config,summary=summary,frames=frames,
            weighting='Sampling probability, not additional loss multiplication',
            information_scope='Patch-only local conditional information; rotation marginalized; excludes SH,priors,damping; not full covariance',
            validation_scope='Fresh disjoint training source patches; both joint and isolated endpoint checks; coordinated improvements protected; not ground truth',
            structural_statistics='All training cameras retained for native coverage/pruning statistics')
        with (self.output/'camera_confidence.jsonl').open('a') as stream:
            stream.write(json.dumps(record,allow_nan=False)+'\n')
        (self.output/'camera_confidence_latest.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
        import csv
        with (self.output/'camera_confidence_latest.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(frames[0]));writer.writeheader();writer.writerows(frames)
        print('[CAMERA CONFIDENCE]',dict(step=iteration,**summary),flush=True)
        return summary

    def assess_hard_filter(self,report,before,after,iteration):
        data,summary=self.camera_confidence.update(report,before,after,self.initial[self.train_ids])
        frames=[dict(frame=int(frame),**{key:value[local].item() for key,value in data.items()})
                for local,frame in enumerate(self.train_ids)]
        summary.update(whitelist_frames=self.train_ids[self.camera_confidence.whitelist].tolist(),
            rejected_frames=self.train_ids[~self.camera_confidence.whitelist].tolist())
        record=dict(step=iteration,mode='hard',config=self.camera_confidence.config,summary=summary,frames=frames,
            scope='Strict whitelist for source and native map NCC neighbors; full-camera BA with patch/ray gross rejection and independent pose-step checks; no ground-truth claim')
        with (self.output/'camera_confidence.jsonl').open('a') as stream:stream.write(json.dumps(record,allow_nan=False)+'\n')
        (self.output/'camera_confidence_latest.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
        import csv
        with (self.output/'camera_confidence_latest.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(frames[0]));writer.writeheader();writer.writerows(frames)
        print('[HARD CAMERA FILTER]',{key:value for key,value in summary.items() if key not in ('whitelist_frames',)},flush=True)
        return summary

    def schedule_event(self,event,iteration,**values):
        with (self.output/'schedule_events.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(event=event,step=iteration,**values),allow_nan=False)+'\n')

    def configure_schedule(self,model,cfg,first_iter):
        if self.settings.pose_update_policy=='lookahead-rgb':
            self.rgb_ssim_weight=float(cfg.regularizer.lambda_ssim)
            if cfg.auto_exposure.enable or not 0<=self.rgb_ssim_weight<1:
                raise ValueError('RGB rollback control requires fixed exposure and a valid SSIM weight')
        if self.settings.map_lr_decay is not None:
            cfg.optimizer.lr_decay_mult=self.settings.map_lr_decay
            (self.output/'geosvr/config.yaml').write_text(cfg.dump())
        if self.resume_state is not None:
            state=self.resume_state
            if state['iteration']!=first_iter-1 or state['steps']!=self.steps:
                raise ValueError('Resume checkpoint iteration/budget mismatch')
            for key,value in state['settings'].items():
                if getattr(self.settings,key)!=value and key not in self.restore_overrides:
                    raise ValueError(f'Resume factor changed: {key}')
            if (state['schedule'] is None)!=(self.schedule is None):
                raise ValueError('Cannot change scheduling mode in an exact continuation')
            self.poses=np.asarray(state['poses']).copy()
            if self.poses.shape!=self.initial.shape or not np.isfinite(self.poses).all():
                raise ValueError('Invalid resumed camera table')
            if self.settings.pose_parameterization=='extrinsic-time':
                self.pose_parameterization.load_state_dict(state['camera_time_state'])
                np.testing.assert_allclose(self.pose_parameterization.compose(),self.poses,atol=1e-10,rtol=0)
            if state['subdiv_meta'].shape!=model.subdiv_meta.shape:
                raise ValueError('Resume sidecar does not match loaded voxel layout')
            model.subdiv_meta=state['subdiv_meta'].to(model.subdiv_meta)
            if self.schedule is not None:
                self.schedule.__dict__.update(state['schedule'])
                model._schedule_low_weight_votes=state['prune_votes'].to(device='cuda')
                model.per_voxel_attr_lst.append('_schedule_low_weight_votes')
                self.schedule_lr_mult=cfg.optimizer.lr_decay_mult
            self.color_degree=model.active_sh_degree
            if self.settings.lidar_weight:
                sampler=state['lidar_sampler']
                if sampler['count']!=self.sampler.count:raise ValueError('LiDAR pool changed since checkpoint')
                self.sampler.order=sampler['order'].to(device='cuda')
                self.sampler.generator.set_state(sampler['generator_state'])
                self.sampler.offset,self.sampler.visits=sampler['offset'],sampler['visits']
            for camera,pose in zip(self.all_cameras,self.poses):set_camera_pose(camera,pose)
            if 'neighbors' in state:
                for camera,neighbors in zip(self.train,state['neighbors']):
                    camera.nearest_id=neighbors
                    camera.nearest_names=[self.train[i].image_name for i in neighbors]
            else:refresh_neighbors(self.train)
            self.save_poses()
            self.schedule_event('restored_state',first_iter-1,voxels=model.num_voxels)
            return
        if self.settings.sh_warmup:
            if first_iter!=1:
                raise ValueError('SH warmup currently requires a fresh field')
            model.active_sh_degree=self.color_degree=0
            cfg.init.sh_degree_init=0
            (self.output/'geosvr/config.yaml').write_text(cfg.dump())
            self.schedule_event('sh_schedule',0,warmup=self.settings.sh_warmup,
                ramp=self.settings.sh_ramp,maximum=model.max_sh_degree,active_degree=0)
        if self.schedule is None:
            return
        if first_iter!=1:
            raise ValueError('Coupled schedule currently requires a fresh field')
        start=2*cfg.procedure.subdivide_every
        end=self.schedule_budget-max(2000,self.schedule_budget//10)
        cfg.procedure.subdivide_from=cfg.procedure.prune_from=start
        cfg.procedure.subdivide_until=cfg.procedure.prune_until=end
        cfg.optimizer.lr_decay_ckpt=[-1]  # Native config parser cannot reload empty lists.
        self.schedule_lr_mult=cfg.optimizer.lr_decay_mult
        model._schedule_low_weight_votes=torch.zeros(model.num_voxels,dtype=torch.int8,device='cuda')
        model.per_voxel_attr_lst.append('_schedule_low_weight_votes')
        (self.output/'geosvr/config.yaml').write_text(cfg.dump())
        self.schedule_event('configured',0,pose_start=self.settings.pose_start,pose_every=self.settings.pose_every,
            recovery_updates=0 if self.settings.map_recovery=='none' else len(self.train),
            recovery_policy=self.settings.map_recovery,pose_until=self.schedule.pose_until,structure_from=start,
            structure_until=end,prune_confirmations=self.settings.prune_confirmations,polish_updates=self.settings.pose_stop_margin)

    def advance_color_schedule(self,model,iteration):
        # Called AFTER the native add-one event so it cannot bypass the warmup.
        from src.geosvr_schedule import desired_sh_degree
        degree=desired_sh_degree(iteration,self.settings.sh_warmup,self.settings.sh_ramp,model.max_sh_degree)
        if degree is not None:
            model.active_sh_degree=degree
            if degree!=self.color_degree:
                self.schedule_event('sh_degree',iteration,previous=self.color_degree,active_degree=degree)
                self.color_degree=degree

    def advance_schedule(self,model,iteration,camera_index):
        if self.schedule is not None:
            self.schedule.observe_camera(camera_index)
        if self.schedule is not None and self.schedule.decay_due(iteration):
            for group in model.optimizer.param_groups:
                group['lr']*=self.schedule_lr_mult
            self.schedule.lr_decayed=True
            self.schedule_event('lr_decay',iteration,multiplier=self.schedule_lr_mult,
                last_pose=self.schedule.last_pose,last_motion=self.schedule.last_motion,
                stable_rounds=self.schedule.stable_rounds)

    def adaptation_flags(self,iteration,prune,subdivide):
        if self.schedule is None:
            return prune,subdivide
        flags=self.schedule.adaptation(iteration,prune,subdivide)
        if any(flags):
            self.schedule_event('adaptation',iteration,prune=bool(flags[0]),subdivide=bool(flags[1]),
                recovered_since=self.schedule.recovery_until,covered_cameras=len(self.schedule.seen_views))
        return flags

    @torch.no_grad()
    def filter_prune(self,model,mask,iteration):
        if self.schedule is None:
            return mask
        votes=model._schedule_low_weight_votes
        confirmations=self.settings.prune_confirmations
        votes.copy_(torch.where(mask,(votes+1).clamp_max(confirmations),0))
        confirmed=mask & (votes>=confirmations)
        self.schedule_event('prune_votes',iteration,candidates=int(mask.sum()),confirmed=int(confirmed.sum()))
        return confirmed

    def save_poses(self):
        write_camera_table(self.output/'pose_final.txt', [dict(frame, w2c=pose)
            for frame,pose in zip(self.meta['frames'], self.poses)])
        if self.settings.pose_parameterization=='extrinsic-time':
            parameter=self.pose_parameterization
            times=parameter.state['times']
            shift=times-parameter.initial_query_times
            np.savez_compressed(self.output/'camera_time_factorization.npz',
                **parameter.state_dict(),initial_extrinsic=parameter.initial_extrinsic,
                timestamps=parameter.image_times,epoch=parameter.trajectory.epoch,
                initial_query_times=parameter.initial_query_times,
                initial_offsets=parameter.initial_query_times-parameter.relative_images,
                offsets=times-parameter.relative_images,offset_updates=shift,
                lower_query_times=parameter.lower,upper_query_times=parameter.upper)
            (self.output/'camera_time_factorization.json').write_text(json.dumps(dict(
                camera_pose='T_cw[i] = E_cl @ inverse(T_wb(t_image[i]+offset[i]) @ T_bl)',
                physical_lidar_trajectory_optimized=False,lidar_rays_and_pointcloud_geometry='unchanged',
                trajectory_interpolation='linear world position + shortest-arc SLERP rotation; analytic time derivative',
                independent_time_offsets=len(times),shared_extrinsic_dof=6,no_time_prior=True,
                decomposition_caveat='Shared extrinsic and clock phase can be ambiguous during constant-twist motion',
                initial_extrinsic=parameter.initial_extrinsic.tolist(),shared_extrinsic=parameter.state['extrinsic'].tolist(),
                max_time_shift_from_initial_association_s=parameter.max_time_shift,
                max_time_step_s=parameter.max_time_step,median_abs_time_update_s=float(np.median(abs(shift))),
                max_abs_time_update_s=float(abs(shift).max()),
                frames_at_domain_bound=np.flatnonzero((times-parameter.lower<1e-6)|(parameter.upper-times<1e-6)).tolist(),
                heldout_extrinsic_frozen=True),indent=2)+'\n')
        elif getattr(self,'pose_parameterization',None) is not None:
            transform,_=self.pose_parameterization.decompose(self.poses[self.train_ids])
            auxiliary=np.linalg.inv(transform)@self.poses
            np.savez_compressed(self.output/'camera_factorization.npz',
                shared_extrinsic=transform,auxiliary_world_to_lidar=auxiliary,
                initial_extrinsic=self.pose_parameterization.initial_extrinsic,
                timestamps=np.asarray([f['timestamp'] for f in self.meta['frames']]))
            (self.output/'camera_factorization.json').write_text(json.dumps(dict(
                camera_pose='T_cw[i] = shared_extrinsic @ auxiliary_world_to_lidar[i]',
                anchor_frame=int(self.train_ids[self.pose_parameterization.anchor]),
                physical_lidar_trajectory_optimized=False,lidar_rays_and_pointcloud_geometry='unchanged',
                initial_extrinsic=self.pose_parameterization.initial_extrinsic.tolist(),
                shared_extrinsic=transform.tolist(),
                auxiliary_pose_role='Camera-only variables, never applied to LiDAR supervision or coloring geometry'),indent=2)+'\n')

    def restore_loop_state(self,model,camera_order,remaining_subdivisions,scale,proportion,cfg):
        if self.resume_state is None:return camera_order,remaining_subdivisions,scale,proportion
        state=self.resume_state
        if len(state['camera_order'])<self.steps:raise ValueError('Checkpoint camera order is too short')
        if 'subdivide_scale' not in state and self.resume_prefix_start:
            raise ValueError('Older continuation checkpoint lacks the original subdivision growth factor')
        # Native resume recalculates growth from remaining events. Preserve the
        # original per-event growth instead, including old fresh-run sidecars.
        count=len(range(cfg.procedure.subdivide_from,cfg.procedure.subdivide_until+1,cfg.procedure.subdivide_every))
        original_scale=cfg.procedure.subdivide_target_scale**(1/max(1,count))
        scale=state.get('subdivide_scale',original_scale)
        proportion=state.get('subdivide_proportion',max(0,(scale-1)/7))
        # The native warmup initializer runs after optimizer_load and otherwise
        # replaces base_lr with the already warmed-up current lr on resume.
        if 'optimizer_lrs' in state:
            for group,saved in zip(model.optimizer.param_groups,state['optimizer_lrs']):
                if group['name']!=saved['name']:raise ValueError('Resume optimizer group order changed')
                group['lr']=saved['lr']
                if 'base_lr' in saved:group['base_lr']=saved['base_lr']
        elif state['iteration']<cfg.optimizer.n_warmup:
            raise ValueError('Older checkpoint lacks learning rates needed to resume within warmup')
        np.random.set_state(state['numpy_rng']);random.setstate(state['python_rng'])
        torch.set_rng_state(state['torch_rng']);torch.cuda.set_rng_state_all(state['cuda_rng'])
        self.schedule_event('restored_rng_and_loop',state['iteration'],remaining_subdivisions=state['remaining_subdivisions'],
            subdivide_scale=scale,subdivide_proportion=proportion)
        return state['camera_order'],state['remaining_subdivisions'],scale,proportion

    def save_training_state(self,model,iteration,camera_order,remaining_subdivisions,scale=None,proportion=None):
        """Commit the camera/controller/RNG sidecar after native model+optimizer saves."""
        sampler=None
        if self.settings.lidar_weight:
            sampler=dict(count=self.sampler.count,offset=self.sampler.offset,visits=self.sampler.visits,
                generator_state=self.sampler.generator.get_state().cpu(),order=self.sampler.order.cpu())
        state=dict(iteration=iteration,steps=self.steps,poses=self.poses.copy(),
            settings=self.settings.__dict__,schedule=None if self.schedule is None else self.schedule.__dict__.copy(),
            lidar_sampler=sampler,subdiv_meta=model.subdiv_meta.detach().cpu(),
            prune_votes=getattr(model,'_schedule_low_weight_votes',torch.empty(0,dtype=torch.int8)).cpu(),
            camera_order=camera_order,remaining_subdivisions=remaining_subdivisions,
            neighbors=[list(camera.nearest_id) for camera in self.train],
            optimizer_lrs=[{key:group[key] for key in ('name','lr','base_lr') if key in group}
                           for group in model.optimizer.param_groups],
            numpy_rng=np.random.get_state(),python_rng=random.getstate(),
            torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all())
        if self.settings.pose_parameterization=='extrinsic-time':
            state['camera_time_state']=self.pose_parameterization.state_dict()
        if self.settings.pose_backend=='shared-surface':
            state['surface_patch_bank']=self.surface_bank.state_dict()
        if self.camera_confidence is not None:state['camera_confidence']=self.camera_confidence.state_dict()
        state['map_camera_selection']=dict(visits=self.map_view_visits.copy(),selection=self.last_map_selection.copy(),
            interval=self.last_map_interval,last_ba_step=self.last_map_ba_step)
        state['lookahead_preview']=self.lookahead_preview
        if self.settings.ba_sampling=='lidar-supported':
            state['lidar_sampling_bank_identity']=self.sampling_bank.identity
            state['lidar_sampling_policy']=self.sampling_bank.config
        if scale is not None:state.update(subdivide_scale=scale,subdivide_proportion=proportion)
        path=self.output/'geosvr/checkpoints'/f'iter{iteration:06d}_svcolor.pt'
        temporary=path.with_suffix('.tmp')
        torch.save(state,temporary);temporary.replace(path)
        print(f'[SVCOLOR CHECKPOINT] {path}',flush=True)

    def add_lidar_loss(self, model, iteration, loss):
        if not self.settings.lidar_weight:
            return loss
        if self.field is None or self.field.signature != model.signature:
            self.field = GeometryRayField(model, near=.02, far=40.)
        ids = self.sampler.sample(self.settings.lidar_batch)
        package = self.field.integrate(self.origins[ids], self.directions[ids], self.ranges[ids],
                                       self.settings.lidar_band, surface=False)
        supported = package['hit_supported']
        term = (2*torch.log1p(package['nll'][supported]/2)).mean() if supported.any() else loss*0
        if not torch.isfinite(term):
            raise FloatingPointError(f'Nonfinite LiDAR loss at iteration {iteration}; refusing to update the scene')
        if iteration % 1000 == 0:
            record = dict(step=iteration, loss=float(term.detach()), coverage=float(supported.float().mean()),
                          visits=self.sampler.visits)
            with (self.output/'lidar_updates.jsonl').open('a') as stream:
                stream.write(json.dumps(record)+'\n')
            print('[SVCOLOR LIDAR]',record,flush=True)
        return loss+self.settings.lidar_weight*term

    @torch.no_grad()
    def update_poses(self, model, pack, iteration, *, camera_order=None):
        settings = self.settings
        due = self.schedule.pose_due(iteration) if self.schedule is not None else (
            settings.pose_enabled and iteration>=settings.pose_start and iteration<=self.steps-settings.pose_stop_margin and
            (iteration-settings.pose_start)%settings.pose_every==0)
        if not due:
            return
        active=None;lookahead=None
        if settings.pose_update_policy=='lookahead-rgb':
            from src.lookahead_pose import lookahead_set,verify_planned_visits
            if camera_order is None:raise ValueError('Look-ahead BA requires the actual native camera order')
            previous_sampling=verify_planned_visits(self.lookahead_preview,self.train_ids,self.map_view_visits,iteration)
            active,visits,interval=lookahead_set(camera_order,iteration,settings.pose_every,
                self.steps,self.steps-settings.pose_stop_margin)
            if not len(active):return
            lookahead=dict(interval=list(interval),frames=self.train_ids[active].tolist(),
                scheduled_visits=visits.tolist(),source='Actual unchanged native camera_order slice',
                previous_sampling_audit=previous_sampling)
            self.lookahead_preview=lookahead
        self.last_map_selection=self.train_ids[self.map_view_visits>0].copy()
        self.last_map_interval=(self.last_map_ba_step+1,iteration)
        self.last_map_ba_step=iteration;self.map_view_visits[:]=0
        if settings.pose_backend=='shared-surface':
            self.update_shared_surface(model,pack,iteration)
            return
        started = perf_counter()
        if not hasattr(self, 'gray'):
            self.gray = grayscale_images(self.train)
        depths = torch.empty_like(self.gray)
        background = depths.new_empty((len(self.train), 3))
        model.freeze_vox_geo()
        try:
            for i, camera in enumerate(self.train):
                depth, bg = depth_and_background(model, camera)
                depths[i].copy_(depth)
                background[i].copy_(bg)
            field = SH0RayField(model, near=.02, far=40.)
            poses = self.poses[self.train_ids]
            photo = None
            if settings.sh_weight and settings.ba_sampling in ('baseline','rendered-depth'):
                try:
                    ray_options = {}
                    if getattr(model,'color_layout','voxel') == 'corner':
                        from src.geosvr_corner import render_corner_sampled_rays
                        ray_options = dict(render_fn=render_corner_sampled_rays,ray_batch=512)
                    elif getattr(model,'color_layout','voxel') == 'corner_sh0':
                        from src.geosvr_mixed import render_mixed_sampled_rays
                        ray_options = dict(render_fn=render_mixed_sampled_rays,ray_batch=512)
                    photo = SHPosePhoto(field, self.train, poses, depths, self.gray, self.intrinsics,
                        np.random.default_rng(settings.seed+3*iteration), settings.sh_weight,
                        sample_rendered_depth=settings.ba_sampling=='rendered-depth',
                        background=background,**ray_options)
                except ValueError as error:
                    if str(error) != 'No opaque textured rays for the SH camera factor':
                        raise
            try:
                from src.ncc_pose_photo import make_pose_patch,rendered_world_normals
                normal_query=(lambda ids,xyz:rendered_world_normals(model,self.train,poses,ids,xyz,self.intrinsics)) if settings.pose_photo=='ncc' else None
                sampler=None;query=RenderedSurface(depths);sampling_started=perf_counter()
                if settings.ba_sampling=='lidar-supported':
                    from src.lidar_ba_sampling import LiDARSupportAtlas,LiDARSupportedSurface
                    if self.field is None or self.field.signature!=model.signature:
                        self.field=GeometryRayField(model,near=.02,far=40.)
                    height,width=self.gray.shape[-2:]
                    atlas=LiDARSupportAtlas(self.sampling_bank,poses,self.intrinsics,(width,height),self.gray.device)
                    sampler=query=LiDARSupportedSurface(atlas,depths,self.field,lidar_band=settings.lidar_band)
                patch = make_pose_patch(None, self.gray, poses, self.intrinsics,
                    np.random.default_rng(settings.seed+iteration), centers=settings.patch_centers,
                    per_pair=settings.patch_per_pair, surface_query=query,
                    **(dict(candidate_depths=depths) if settings.ba_sampling=='rendered-depth' else {}),
                    **(dict(candidate_sampler=sampler) if sampler is not None else {}),
                    metric=settings.pose_photo,normal_query=normal_query,radius=settings.ncc_radius,sigma=settings.ncc_sigma)
                sampling_seconds=perf_counter()-sampling_started
                if sampler is not None and settings.sh_weight:
                    try:
                        photo=SHPosePhoto(field,self.train,poses,depths,self.gray,self.intrinsics,
                            np.random.default_rng(settings.seed+3*iteration),settings.sh_weight,
                            background=background,pixel_candidates=sampler.source_pixels,pixel_weights=sampler.source_weights)
                    except ValueError as error:
                        if str(error)!='No opaque textured rays for the SH camera factor':raise
                relative = validation = None
                diagnostic = {}
                confidence_check=None
                if self.camera_confidence is not None:
                    from src.camera_confidence import validation_patch
                    confidence_check=validation_patch(self.gray,RenderedSurface(depths),poses,self.intrinsics,patch,
                        np.random.default_rng(settings.seed+810001+iteration))
                if settings.pose_safeguard!='off':
                    from src.pose_safeguards import prepare_pose_safeguards, frame_term_cost
                    patch,photo,relative,validation = prepare_pose_safeguards(patch,photo,
                        self.initial[self.train_ids],
                        [self.meta['frames'][i]['timestamp'] for i in self.train_ids],settings,
                        np.random.default_rng(settings.seed+700001+iteration))
                    for name,term,is_pair in (('patch',patch,True),('sh',photo,False),('relative',relative,True)):
                        diagnostic[name+'_before']=frame_term_cost(term,poses,len(poses),pair_term=is_pair)
                    if validation is not None:diagnostic['validation_before']=validation.statistics(poses)
                confidence_summary=None
                if settings.camera_confidence=='hard':
                    from src.hard_camera_filter import solve_gross_ba
                    refined,history,hard_report=solve_gross_ba(poses,self.initial[self.train_ids],patch,photo,
                        confidence_check,self.intrinsics,steps=settings.pose_steps,
                        anchors=self.camera_confidence.whitelist,parameterization=self.pose_parameterization)
                    confidence_summary=self.assess_hard_filter(hard_report,poses,refined,iteration)
                else:
                    parameterization=self.pose_parameterization
                    solve_active=active
                    if sampler is not None:
                        a,b=patch.a[::5].cpu().numpy(),patch.b[::5].cpu().numpy()
                        groups=np.unique(np.column_stack((np.r_[a,b],np.r_[patch.groups,patch.groups])),axis=0)
                        counts=np.bincount(groups[:,0],minlength=len(poses))
                        solve_active=active[counts[active]>=6]
                    if active is not None and len(solve_active):parameterization=parameterization.active_view(solve_active)
                    if active is not None and not len(solve_active):refined,history=poses.copy(),[]
                    else:
                        refined, history = solve_pose_system(poses, self.initial[self.train_ids], patch, photo,
                            settings.pose_steps, pose_rotation_sigma=.06, pose_position_sigma=.20,
                            parameterization=parameterization,relative_prior=relative,validation=validation)
                    if self.camera_confidence is not None:
                        confidence_summary=self.assess_camera_confidence(patch,confidence_check,poses,refined,iteration)
                if lookahead is not None:
                    from src.lookahead_pose import rendered_rgb_losses,accept_rgb_updates
                    rgb_started=perf_counter()
                    before_rgb=rendered_rgb_losses(model,self.train,poses,active,self.rgb_ssim_weight)
                    after_rgb=rendered_rgb_losses(model,self.train,refined,active,self.rgb_ssim_weight)
                    refined,rgb_rows=accept_rgb_updates(poses,refined,active,before_rgb,after_rgb)
                    for row in rgb_rows:row['frame']=int(self.train_ids[row.pop('camera')])
                    lookahead.update(accepted=sum(r['accepted'] for r in rgb_rows),
                        rolled_back_frames=[r['frame'] for r in rgb_rows if r['changed'] and not r['accepted']],
                        rgb_before=float(before_rgb.mean()),rgb_candidate=float(after_rgb.mean()) if np.isfinite(after_rgb).all() else None,
                        rgb_accepted=float(np.mean([r['candidate'] if r['accepted'] else r['before'] for r in rgb_rows])),
                        rgb_metric=dict(mse_weight=1-self.rgb_ssim_weight,ssim_weight=self.rgb_ssim_weight,
                            pixels='Native full image, ss=1; no masks or augmentation'),
                        rgb_check_seconds=perf_counter()-rgb_started)
                    with (self.output/'lookahead_rgb.jsonl').open('a') as stream:
                        stream.write(json.dumps(dict(step=iteration,**lookahead,cameras=rgb_rows),allow_nan=False)+'\n')
                if settings.pose_safeguard!='off':
                    for name,term,is_pair in (('patch',patch,True),('sh',photo,False),('relative',relative,True)):
                        diagnostic[name+'_after']=frame_term_cost(term,refined,len(poses),pair_term=is_pair)
                    if validation is not None:diagnostic['validation_after']=validation.statistics(refined)
                    from scipy.spatial.transform import Rotation
                    from_init=np.linalg.norm(np.linalg.inv(refined)[:,:3,3]-np.linalg.inv(self.initial[self.train_ids])[:,:3,3],axis=1)
                    angle=np.rad2deg(Rotation.from_matrix(refined[:,:3,:3]@self.initial[self.train_ids,:3,:3].transpose(0,2,1)).magnitude())
                    frames=[]
                    for local,frame in enumerate(self.train_ids):
                        item=dict(frame=int(frame),position_from_init_m=float(from_init[local]),rotation_from_init_deg=float(angle[local]))
                        item.update({name:float(value[local]) for name,value in diagnostic.items()})
                        if validation is not None:
                            item['validation_samples']=int(validation.count[local])
                            item['validation_independent_groups']=int(validation.independent_groups[local])
                        frames.append(item)
                    with (self.output/'pose_frame_updates.jsonl').open('a') as stream:
                        stream.write(json.dumps(dict(step=iteration,frames=frames),allow_nan=False)+'\n')
                else:
                    # Record motion without extra ray evaluations or changing
                    # the baseline objective; useful for representation tests.
                    from scipy.spatial.transform import Rotation
                    from_init=np.linalg.norm(np.linalg.inv(refined)[:,:3,3]-np.linalg.inv(self.initial[self.train_ids])[:,:3,3],axis=1)
                    angle=np.rad2deg(Rotation.from_matrix(refined[:,:3,:3]@self.initial[self.train_ids,:3,:3].transpose(0,2,1)).magnitude())
                    frames=[dict(frame=int(frame),position_from_init_m=float(from_init[local]),
                                 rotation_from_init_deg=float(angle[local])) for local,frame in enumerate(self.train_ids)]
                    with (self.output/'pose_frame_updates.jsonl').open('a') as stream:
                        stream.write(json.dumps(dict(step=iteration,frames=frames),allow_nan=False)+'\n')
                self.poses[self.train_ids] = refined
                if settings.pose_parameterization=='extrinsic-time':
                    self.poses=self.pose_parameterization.compose()
                for camera, pose in zip(self.train, refined):
                    set_camera_pose(camera, pose)
                refresh_neighbors(self.train)
                record = dict(step=iteration, patches=patch.patch_count, history=history,
                    ba_sh_weight=settings.sh_weight,
                    pose_photo=settings.pose_photo,patch_samples=getattr(patch,'samples',5),
                    sh_rays=len(photo.ids) if photo is not None else 0,
                    median_camera_update_m=float(np.median(np.linalg.norm(
                        np.linalg.inv(poses)[:, :3, 3]-np.linalg.inv(refined)[:, :3, 3],axis=1))))
                if settings.pose_photo=='ncc':
                    covered=np.unique(np.r_[patch.source,patch.target])
                    record.update(supported_cameras=len(covered),
                        unsupported_frames=self.train_ids[np.setdiff1d(np.arange(len(self.train_ids)),covered)].tolist())
                if confidence_summary is not None:record['camera_confidence']=confidence_summary
                if lookahead is not None:record['lookahead_rgb']=lookahead
                if settings.ba_sampling=='rendered-depth':
                    stride=5 if settings.pose_photo=='gray' else 1
                    a,b=patch.a[::stride].cpu().numpy(),patch.b[::stride].cpu().numpy()
                    groups=np.unique(np.column_stack((np.r_[a,b],np.r_[patch.groups,patch.groups])),axis=0)
                    counts=np.bincount(groups[:,0],minlength=len(poses))
                    source_counts=np.bincount(np.unique(patch.groups)//settings.patch_centers,minlength=len(poses))
                    sampling=dict(step=iteration,mode='rendered-depth',depth_convention='camera-Z metres',max_depth_m=30.,
                        patches=patch.patch_count,source_patches=source_counts.tolist(),endpoint_groups=counts.tolist(),
                        candidate_pixel_counts=patch.candidate_pixel_counts.tolist(),
                        ba_movable_frames=self.train_ids[active if active is not None else np.arange(len(poses))].tolist(),
                        sh_rays=record['sh_rays'],sampling_seconds=sampling_seconds,
                        weighted_patch_equivalent=float(patch.patch_count),weighted_sh_ray_equivalent=float(record['sh_rays']),
                        min_patch_weight=1.,mean_patch_weight=1.,return_mass_is_hard_gate=False)
                    record['ba_sampling']=sampling
                    with (self.output/'ba_sampling.jsonl').open('a') as stream:stream.write(json.dumps(sampling,allow_nan=False)+'\n')
                if sampler is not None:
                    sampling=dict(step=iteration,mode='lidar-supported',patches=patch.patch_count,
                        source_patches=[len(p) for p in sampler.source_pixels],
                        endpoint_groups=counts.tolist(),ba_movable_frames=self.train_ids[solve_active].tolist(),
                        sh_rays=record['sh_rays'],sampling_seconds=sampling_seconds,**sampler.statistics)
                    sampling.update(weighted_patch_equivalent=float(patch.patch_weights.sum()),
                        weighted_sh_ray_equivalent=float(photo.ray_weights.sum()) if photo is not None else 0.,
                        min_patch_weight=float(patch.patch_weights.min()),mean_patch_weight=float(patch.patch_weights.mean()),
                        return_mass_is_hard_gate=False)
                    record['ba_sampling']=sampling
                    with (self.output/'ba_sampling.jsonl').open('a') as stream:stream.write(json.dumps(sampling,allow_nan=False)+'\n')
                if settings.pose_safeguard!='off':
                    record.update(pose_safeguard=settings.pose_safeguard,
                        relative_edges=len(relative.pairs) if relative is not None else 0,
                        validation_patches=validation.patch.patch_count if validation is not None else 0,
                        validation_rolled_back_frames=sorted({int(self.train_ids[i]) for h in history
                            for i in h.get('validation_rolled_back_trials',[])}))
                if self.schedule is not None:
                    from src.geosvr_schedule import projected_motion
                    points=patch.xyz.cpu().numpy()
                    motion=projected_motion(poses,refined,np.concatenate((points,points)),
                        np.concatenate((patch.a.cpu().numpy(),patch.b.cpu().numpy())),self.intrinsics)
                    motion['accepted_steps']=sum(h['accepted'] for h in history)
                    changed=bool(np.max(np.abs(poses-refined))>1e-10)
                    record['schedule']=self.schedule.after_pose(iteration,motion,changed)
                    if changed:
                        model.subdiv_meta.zero_()
                        self.schedule_event('pose_changed_stats_reset',iteration,**record['schedule'])
            except ValueError as error:
                if str(error) not in ('No mutually visible candidate patches','All patches failed the depth or visibility check','No reliable planar NCC patches','No inlier patches after gross-error detection'):
                    raise
                record = dict(step=iteration, skipped=str(error))
                if self.schedule is not None:
                    record['schedule']=self.schedule.after_pose(iteration,{},False)
        finally:
            model.unfreeze_vox_geo()
        record['seconds'] = perf_counter()-started
        self.save_poses()
        with (self.output/'pose_updates.jsonl').open('a') as stream:
            stream.write(json.dumps(record, allow_nan=False)+'\n')
        print('[SVCOLOR POSE]', record,flush=True)

    @torch.no_grad()
    def update_shared_surface(self,model,pack,iteration):
        from src.shared_surface_ba import surface_update
        started=perf_counter()
        if not hasattr(self,'gray'):self.gray=grayscale_images(self.train)
        depths=torch.empty_like(self.gray)
        model.freeze_vox_geo()
        try:
            for i,camera in enumerate(self.train):depths[i]=depth_and_background(model,camera)[0]
            refined,record=surface_update(self,model,self.gray,depths,self.poses[self.train_ids],
                self.initial[self.train_ids],iteration,parameterization=self.pose_parameterization,
                steps=self.settings.pose_steps)
            self.poses[self.train_ids]=refined
            for camera,pose in zip(self.train,refined):set_camera_pose(camera,pose)
            refresh_neighbors(self.train)
        except ValueError as error:
            if not str(error).startswith(('Insufficient shared','Insufficient concentrated','No LiDAR-supported')):raise
            record=dict(step=iteration,backend='shared-surface',skipped=str(error))
        finally:model.unfreeze_vox_geo()
        record['seconds']=perf_counter()-started
        self.save_poses()
        with (self.output/'pose_updates.jsonl').open('a') as stream:stream.write(json.dumps(record,allow_nan=False)+'\n')
        print('[SHARED SURFACE POSE]',{k:v for k,v in record.items() if k!='patch_bank_ids'},flush=True)

    def preview(self, model, cameras, iteration):
        if iteration % 1000 == 0:
            for name in ('_geo_grid_pts','_sh0','_shs'):
                if not torch.isfinite(getattr(model,name)).all():
                    raise FloatingPointError(f'Nonfinite {name} at iteration {iteration}')
        write_training_preview(self.output/'mid', model, cameras, iteration)
        if iteration%1000==0:
            from src.pose_preview import write_pose_preview
            selection=self.last_map_selection
            interval=self.last_map_interval
            whitelist=self.settings.camera_confidence=='hard'
            planned=self.settings.pose_update_policy=='lookahead-rgb' and self.lookahead_preview is not None
            if planned:
                selection=self.lookahead_preview['frames'];interval=self.lookahead_preview['interval']
            elif whitelist:
                selection=self.train_ids[self.camera_confidence.whitelist]
                interval=(self.last_map_ba_step+1,min(self.steps,self.last_map_ba_step+self.settings.pose_every))
                if self.last_map_ba_step>=self.steps-self.settings.pose_stop_margin:interval=(self.last_map_ba_step+1,self.steps)
            elif iteration>self.last_map_ba_step:
                selection=self.train_ids[self.map_view_visits>0]
                interval=(self.last_map_ba_step+1,iteration)
            write_pose_preview(self.output/'mid'/f'{iteration:06d}_pose.png',self.poses,self.initial,
                np.asarray(self.meta['intrinsics']),self.meta['image_size'],selection,
                iteration=iteration,interval=interval,whitelist=whitelist,lookahead=planned)

    @torch.no_grad()
    def finalize(self, model, pack):
        if self.settings.pose_update_policy=='lookahead-rgb':
            from src.lookahead_pose import verify_planned_visits
            tail=verify_planned_visits(self.lookahead_preview,self.train_ids,self.map_view_visits,self.steps)
            (self.output/'lookahead_rgb_tail.json').write_text(json.dumps(tail,indent=2)+'\n')
        if self.schedule is not None:
            self.schedule_event('final_audit',self.steps,last_pose=self.schedule.last_pose,
                stable_rounds=self.schedule.stable_rounds,pose_updates_stable=self.schedule.stable_rounds>=3,
                map_updates_after_last_pose=self.steps-self.schedule.last_pose,
                lr_decayed=self.schedule.lr_decayed,pending_prune=self.schedule.pending_prune,
                pending_subdivide=self.schedule.pending_subdivide)
        if self.settings.pose_enabled and len(self.test_ids):
            gray = grayscale_images(self.all_cameras)
            meta = dict(self.meta, intrinsics=self.intrinsics.tolist())
            if self.settings.pose_backend=='shared-surface':
                from src.shared_surface_ba import localize_shared_surface
                self.poses,report=localize_shared_surface(self,model)
            else:
                self.poses, report = localize_heldout_cameras(model, self.all_cameras, gray, meta,
                    self.train_ids, self.test_ids, self.initial, self.poses,
                    rounds=self.settings.heldout_rounds, sampling='resample',
                    time_parameterization=self.pose_parameterization if self.settings.pose_parameterization=='extrinsic-time' else None,
                    photo_metric=self.settings.pose_photo,ncc_radius=self.settings.ncc_radius,ncc_sigma=self.settings.ncc_sigma,
                    hard_filter=self.settings.camera_confidence=='hard',
                    sample_rendered_depth=self.settings.ba_sampling=='rendered-depth',
                    safeguard_settings=self.settings if self.settings.pose_safeguard!='off' else None)
            report.update(requested_rounds=self.settings.heldout_rounds,
                          lm_steps_per_round=4, sampling='resample', field_frozen=True,
                          shared_extrinsic_fixed=self.settings.pose_parameterization in ('extrinsic-body','extrinsic-time'),
                          query_parameterization='independent time offset' if self.settings.pose_parameterization=='extrinsic-time' else 'camera SE3')
            for camera, pose in zip(self.all_cameras, self.poses):
                set_camera_pose(camera, pose)
            (self.output/'heldout_pose.json').write_text(json.dumps(report,indent=2)+'\n')
        self.save_poses()
        if self.field is not None:
            del self.field
