"""Track-free camera and LiDAR pose refinement in the official SVRaster loop."""
from copy import copy
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from src.dataloader.lidar_rays import load_lidar_rays
from src.corner_ray_pose import SH0RayField
from src.dataloader.pose_inputs import camera_table, interpolate_heldout_poses, write_camera_table
from src.lidar_field import LidarRayField
from src.lidar_pose_ba import LidarKeyframes
from src.lidar_ray_loss import first_return_nll
from src.pose_solver import solve_pose_system
from src.sh_pose_photo import SHPosePhoto
from src.surface_patch_pose import SurfacePatchPhoto
from src.utils.image_utils import im_tensor2np


@dataclass(frozen=True)
class BASettings:
    pose_start: int = 2000
    pose_every: int = 1500
    pose_steps: int = 3
    lidar_weight: float = 0.002
    lidar_rays_per_step: int = 512
    lidar_half_band_m: float = 0.15
    camera_sh_weight: float = 0.
    optimize_lidar: bool = False
    lidar_keyframe_stride: int = 8
    seed: int = 3721


def prepare_ba_input(meta, pose_path, prepared):
    """Stage an EasyColor adapter with native RGB, the PnP poses and metric scene bounds."""
    initial = camera_table(pose_path, meta['frames'])
    rays = load_lidar_rays(meta, 192, seed=BASettings.seed)
    xyz = rays.origins + rays.ranges[:, None] * rays.directions
    bounds = np.stack((xyz.min(0), xyz.max(0)))
    staged = dict(meta, format='svraster_easycolor_v1', bounds=bounds.tolist(),
                  point_cloud='lidar_points.npy', camera_pose_source=str(pose_path),
                  frames=[dict(f, w2c=p.tolist()) for f, p in zip(meta['frames'], initial)])
    prepared.mkdir(parents=True)
    (prepared / 'easycolor.json').write_text(json.dumps(staged) + '\n')
    np.save(prepared / staged['point_cloud'], xyz)
    return staged


@torch.no_grad()
def reliable_depth(model, camera, max_depth=30.):
    """Keep opaque pixels with closely agreeing mean and median camera-Z depth."""
    pkg = model.render(camera, ss=1., output_depth=True, output_T=True)
    alpha = 1 - pkg['T'][0]
    median = pkg['depth'][2]
    mean = pkg['depth'][0] / alpha.clamp_min(1e-6)
    valid = (alpha > .85) & (median > .5) & (median < max_depth)
    valid &= (mean - median).abs() < .12 + .025 * median
    return torch.where(valid, median, 0.)


def camera_with_pose(camera, pose):
    query = copy(camera)
    query.w2c = torch.as_tensor(pose, dtype=camera.w2c.dtype, device=camera.w2c.device)
    query.c2w = query.w2c.inverse().contiguous()
    return query


@torch.no_grad()
def write_training_preview(directory, model, cameras, iteration):
    if iteration % 1000:
        return
    rows = []
    indices = np.linspace(0, len(cameras) - 1, min(4, len(cameras)), dtype=int)
    for index in indices:
        camera = cameras[index]
        pkg = model.render(camera, ss=1., output_depth=True, output_normal=True, output_T=True)
        depth = pkg['depth'][2]
        valid = (pkg['T'][0] <= .5) & torch.isfinite(depth) & (depth > 0)
        median_normal = camera.depth2normal(torch.where(valid, depth, 0.))
        neighbors_valid = torch.zeros_like(valid)
        neighbors_valid[1:-1, 1:-1] = (valid[1:-1, 1:-1] & valid[:-2, 1:-1] & valid[2:, 1:-1]
                                      & valid[1:-1, :-2] & valid[1:-1, 2:])
        normal = torch.where(valid, pkg['normal'] * .5 + .5, 0.)
        median_normal = torch.where(neighbors_valid, median_normal * .5 + .5, 0.)
        rows.append(np.concatenate([im_tensor2np(image) for image in
                                     (camera.image, pkg['color'], normal, median_normal)], axis=1))
    directory.mkdir(exist_ok=True)
    path = directory / f'{iteration:06d}.jpg'
    if not cv2.imwrite(str(path), np.concatenate(rows)[..., ::-1]):
        raise OSError(f'Cannot write training preview {path}')


def grayscale_images(cameras):
    first = cameras[0]
    gray = torch.empty((len(cameras), first.image_height, first.image_width), device=first.w2c.device)
    for i, camera in enumerate(cameras):
        rgb = camera.image.permute(1, 2, 0).contiguous().cpu().numpy()
        im = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (0, 0), 1.)
        gray[i].copy_(torch.from_numpy(im))
    return gray


@torch.no_grad()
def localize_heldout_cameras(model, cameras, gray, meta, train_ids, test_ids, initial, training_poses,
                             *, rounds=4, observer=None, sampling='resample', time_parameterization=None,
                             safeguard_settings=None,photo_metric='gray',ncc_radius=3,ncc_sigma=.2,
                             hard_filter=False,sample_rendered_depth=False):
    """Estimate held-out poses against fixed training cameras and a frozen model."""
    if rounds<=0:
        raise ValueError('Held-out localization requires a positive round budget')
    if sampling not in ('resample','fixed'):
        raise ValueError('Expected fixed or resampled patch candidates')
    if hard_filter and (time_parameterization is not None or safeguard_settings is not None or photo_metric!='gray'):
        raise ValueError('Hard query filtering requires free SE3 gray localization without other safeguards')
    timestamps = [frame['timestamp'] for frame in meta['frames']]
    poses = training_poses.copy()
    if time_parameterization is None:
        poses[test_ids] = interpolate_heldout_poses(initial, training_poses, timestamps, train_ids, test_ids)
    else:
        # Shared extrinsic is learned from training RGB only, then frozen.
        poses = time_parameterization.compose()
        np.testing.assert_allclose(poses[train_ids], training_poses[train_ids], atol=1e-10)
    reference = poses.copy()
    # Each query has anchors on both sides when possible, including wider baselines.
    neighbours = (-12, -8, -4, -2, -1, 0, 1, 3, 7, 11)
    pairs = []
    for target in test_ids:
        index = np.searchsorted(train_ids, target)
        anchors = np.unique(np.clip(index + np.asarray(neighbours), 0, len(train_ids) - 1))
        pairs.extend((int(train_ids[anchor]), int(target)) for anchor in anchors)

    depths = torch.empty_like(gray)
    for frame in train_ids:
        depths[frame].copy_(reliable_depth(model, camera_with_pose(cameras[frame], poses[frame])))
    intrinsics = np.asarray(meta['intrinsics'])
    support = np.zeros(len(cameras), dtype=int)
    records = []
    rng = np.random.default_rng(BASettings.seed)
    for index in range(rounds):
        if sampling=='fixed':
            rng=np.random.default_rng(BASettings.seed)
        for frame in test_ids:
            depths[frame].copy_(reliable_depth(model, camera_with_pose(cameras[frame], poses[frame])))
        try:
            from src.ncc_pose_photo import make_pose_patch,rendered_world_normals
            normal_query=(lambda ids,xyz:rendered_world_normals(model,cameras,poses,ids,xyz,intrinsics)) if photo_metric=='ncc' else None
            patch = make_pose_patch(None, gray, poses, intrinsics, rng,
                                      centers=256, per_pair=48,
                                      surface_query=RenderedSurface(depths), pairs=pairs,metric=photo_metric,
                                      **(dict(candidate_depths=depths) if sample_rendered_depth else {}),
                                      normal_query=normal_query,radius=ncc_radius,sigma=ncc_sigma)
        except ValueError as error:
            if str(error) not in ('No mutually visible candidate patches',
                                  'All patches failed the depth or visibility check','No reliable planar NCC patches'):
                raise
            records.append(dict(round=index + 1, patches=0, skipped=str(error)))
            continue
        support += patch.target_patch_counts
        active = test_ids[patch.target_patch_counts[test_ids] > 0]
        relative = validation = None
        if safeguard_settings is not None:
            from src.pose_safeguards import prepare_pose_safeguards
            patch,_,relative,validation = prepare_pose_safeguards(patch,None,initial,timestamps,
                safeguard_settings,np.random.default_rng(BASettings.seed+900001+index),movable=active)
        time_view = (time_parameterization.view(np.arange(len(poses)), active, optimize_extrinsic=False)
                     if time_parameterization is not None else None)
        gross_report=None
        if hard_filter:
            from src.camera_confidence import validation_patch
            from src.hard_camera_filter import solve_gross_ba
            check=validation_patch(gray,RenderedSurface(depths),poses,intrinsics,patch,
                np.random.default_rng(BASettings.seed+910001+index),pairs=pairs)
            fixed_anchors=np.zeros(len(poses),dtype=bool);fixed_anchors[train_ids]=True
            poses,history,gross_report=solve_gross_ba(poses,reference,patch,None,check,intrinsics,
                steps=4,anchors=fixed_anchors,movable=active,rotation_sigma=.04,position_sigma=.16)
        else:
            poses, history = solve_pose_system(
                poses, reference, patch, None, 4, pose_rotation_sigma=.04,
                pose_position_sigma=.16, movable_cameras=active if time_view is None else None,
                parameterization=time_view,
                relative_prior=relative,validation=validation,
            )
        record = dict(round=index + 1, patches=patch.patch_count,
                      pose_photo=photo_metric,patch_samples=getattr(patch,'samples',5),
                      supported_frames=len(active), history=history)
        if sample_rendered_depth:record['ba_sampling']='rendered-depth'
        if gross_report is not None:
            record.update(gross_errors=gross_report['proposal'],
                independently_supported_frames=int(gross_report['guard'].supported[test_ids].sum()))
        if safeguard_settings is not None:
            record.update(pose_safeguard=safeguard_settings.pose_safeguard,
                validation_patches=validation.patch.patch_count if validation is not None else 0,
                relative_edges=len(relative.pairs) if relative is not None else 0)
        records.append(record)
        print(f'[HELDOUT POSE] {record}', flush=True)
        if observer is not None:
            observer(index+1, poses.copy(), record)
    if not np.array_equal(training_poses[train_ids], poses[train_ids]):
        raise RuntimeError('Held-out pose solve moved a training camera')
    displacement = np.linalg.norm(
        np.linalg.inv(poses[test_ids])[:, :3, 3] - np.linalg.inv(reference[test_ids])[:, :3, 3], axis=1,
    )
    report = dict(rounds=records, supported_frames=int((support[test_ids] > 0).sum()),
                  moved_frames=int((np.abs(poses[test_ids] - reference[test_ids]).max(axis=(1, 2)) > 1e-8).sum()),
                  median_centre_update_m=float(np.median(displacement)),
                  unsupported_frames=test_ids[support[test_ids] == 0].tolist())
    return poses, report


class RenderedSurface:
    """Bilinear queries on frozen native-resolution SVRaster depth maps."""

    def __init__(self, depth):
        self.depth = depth

    def __call__(self, c2w, camera_ids, pixels, k):
        shape = pixels.shape[:-1]
        ids = np.broadcast_to(camera_ids, shape).ravel().copy()
        device = self.depth.device
        ids = torch.as_tensor(ids, device=device)
        uv = torch.as_tensor(pixels.reshape(-1, 2), dtype=self.depth.dtype, device=device)
        poses = torch.as_tensor(c2w, dtype=self.depth.dtype, device=device)
        k = torch.as_tensor(k, dtype=self.depth.dtype, device=device)
        _, height, width = self.depth.shape
        far_corner = uv.new_tensor([width - 1, height - 1])
        inside = ((uv >= 0) & (uv < far_corner)).all(1)
        base = uv.floor().long()
        x, y = base[:, 0].clamp(0, width - 2), base[:, 1].clamp(0, height - 2)
        corners = torch.stack((self.depth[ids, y, x], self.depth[ids, y, x + 1],
                               self.depth[ids, y + 1, x], self.depth[ids, y + 1, x + 1]), dim=-1)
        u, v = (uv - base).unbind(1)
        weights = torch.stack(((1 - u) * (1 - v), u * (1 - v), (1 - u) * v, u * v), dim=1)
        z = (weights * corners).sum(1)
        valid = inside & (corners.amin(1) > 0)
        valid &= corners.amax(1) - corners.amin(1) < .08 + .02 * z
        local = torch.cat(((uv - k[:2, 2]) / k.diagonal()[:2], torch.ones_like(z[:, None])), dim=1)
        q = local * z[:, None]
        world = torch.bmm(poses[ids, :3, :3], q.unsqueeze(2)).squeeze(2) + poses[ids, :3, 3]
        return (world.cpu().numpy().reshape(*shape, 3), q.norm(dim=1).cpu().numpy().reshape(shape),
                valid.cpu().numpy().reshape(shape))


class SharedFieldBA:
    """Add a weak LiDAR factor and a pose block to official density and SH training."""

    def __init__(self, meta, train_ids, steps, output, settings, geometry=None):
        self.meta = meta
        self.train_ids = train_ids
        self.initial = np.asarray([f['w2c'] for f in meta['frames']])
        self.poses = self.initial.copy()
        self.steps = steps
        self.output = Path(output)
        self.settings = settings
        self.geometry_settings = geometry
        self.geometry = None
        self.intrinsics = np.asarray(meta['intrinsics'])
        self.field = None
        self.rays = None
        self.lidar_keys = None
        self.sampler = torch.Generator(device='cuda').manual_seed(settings.seed)
        self.history = []

    def initialize(self, cameras):
        frames = self.meta['frames']
        if [c.image_name for c in cameras] != [Path(frames[i]['image']).name for i in self.train_ids]:
            raise ValueError('Official training camera order differs from the BA frame table')
        if self.settings.lidar_weight:
            self.rays = load_lidar_rays(self.meta, 128, seed=self.settings.seed)
        if self.settings.optimize_lidar:
            self.lidar_keys = LidarKeyframes(self.rays, stride=self.settings.lidar_keyframe_stride)
        if self.geometry_settings is not None and self.geometry_settings.mode != 'off':
            from src.geometry_regularization import GeometryRegularizer

            self.geometry = GeometryRegularizer(self.geometry_settings, cameras)
        self._save_poses()

    def configure_render(self, options, iteration):
        if self.geometry is not None:
            self.geometry.configure_render(options, iteration)

    def add_geometry_loss(self, model, camera, package, iteration, loss):
        if self.geometry is not None:
            term = self.geometry.loss(model, camera, package, iteration)
            if iteration % 1000 == 0:
                record = dict(step=iteration, loss=float(term.detach()), **self.geometry.metrics)
                with (self.output / 'geometry_updates.jsonl').open('a') as stream:
                    stream.write(json.dumps(record) + '\n')
                print(f'[GEOMETRY] {record}', flush=True)
            return loss + term
        return loss

    def _save_poses(self):
        path = self.output / 'pose_final.txt'
        temp = path.with_suffix('.tmp')
        write_camera_table(temp, [dict(f, w2c=p) for f, p in zip(self.meta['frames'], self.poses)])
        temp.replace(path)

    def add_lidar_loss(self, model, iteration, loss):
        if self.rays is None:
            return loss
        if self.field is None or self.field.signature != model.signature:
            self.field = LidarRayField(model, self.rays, self.settings.lidar_half_band_m)
            self.covered = self.field.covered.nonzero(as_tuple=True)[0]
            print(f'[LIDAR] step={iteration} covered={len(self.covered)}/{self.field.ray_count}', flush=True)
        if not len(self.covered):
            return loss
        rays = torch.randint(len(self.covered), (self.settings.lidar_rays_per_step,),
                             generator=self.sampler, device=self.covered.device)
        free, hit = self.field.optical_depth(self.covered[rays])
        robust = 2 * torch.log1p(first_return_nll(free, hit) / 2)
        factor = robust.mean()
        if iteration % 1000 == 0:
            print(f'[LIDAR] step={iteration} robust_return_nll={float(factor):.5f}', flush=True)
        return loss + self.settings.lidar_weight * factor

    @torch.no_grad()
    def update_poses(self, model, cameras, iteration):
        settings = self.settings
        if (iteration < settings.pose_start or iteration > self.steps - 500 or
                (iteration - settings.pose_start) % settings.pose_every):
            return
        started = perf_counter()
        device = model._geo_grid_pts.device
        if not hasattr(self, 'gray'):
            self.gray = grayscale_images(cameras)
        depths = torch.empty_like(self.gray)
        model.freeze_vox_geo()
        try:
            for i, camera in enumerate(cameras):
                depths[i].copy_(reliable_depth(model, camera))
        finally:
            model.unfreeze_vox_geo()
        poses = self.poses[self.train_ids]
        rng = np.random.default_rng(settings.seed + iteration)
        shared = SH0RayField(model, near=.02, far=40.) if settings.camera_sh_weight or self.lidar_keys else None
        photo = None
        if settings.camera_sh_weight:
            try:
                photo = SHPosePhoto(shared, cameras, poses, depths, self.gray, self.intrinsics,
                                    np.random.default_rng(settings.seed + 3 * iteration), settings.camera_sh_weight)
            except ValueError as error:
                if str(error) != 'No opaque textured rays for the SH camera factor':
                    raise
        try:
            patch = SurfacePatchPhoto(None, self.gray, poses, self.intrinsics, rng,
                                      surface_query=RenderedSurface(depths))
        except ValueError as error:
            if str(error) not in ('No mutually visible candidate patches',
                                  'All patches failed the depth or visibility check'):
                raise
            record = dict(step=iteration, patches=0, skipped=str(error), seconds=perf_counter() - started)
        else:
            refined, history = solve_pose_system(poses, self.initial[self.train_ids], patch,
                                                photo, settings.pose_steps,
                                                pose_rotation_sigma=.06, pose_position_sigma=.20)
            self.poses[self.train_ids] = refined
            w2c = torch.as_tensor(refined, dtype=torch.float32, device=device)
            c2w = torch.linalg.inv(w2c).contiguous()
            for camera, w, c in zip(cameras, w2c, c2w):
                camera.w2c, camera.c2w = w, c
            self._save_poses()
            record = dict(step=iteration, patches=patch.patch_count, history=history,
                          mean_camera_centre_update_m=float(np.linalg.norm(
                              np.linalg.inv(poses)[:, :3, 3] - np.linalg.inv(refined)[:, :3, 3], axis=1
                          ).mean()), seconds=perf_counter() - started)
        record['sh_rays'] = len(photo.ids) if photo is not None else 0
        if self.lidar_keys is not None:
            lidar = self.lidar_keys.update(shared)
            if lidar['accepted']:
                self.rays = self.lidar_keys.correct_rays(self.lidar_keys.rays)
                self.field = None
            self.lidar_keys.save(self.output, self.meta)
            record['lidar'] = lidar
        self.history.append(record)
        with (self.output / 'pose_updates.jsonl').open('a') as f:
            f.write(json.dumps(record, allow_nan=False) + '\n')
        print(f'[POSE BA] {record}', flush=True)
