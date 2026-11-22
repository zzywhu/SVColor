"""Sparse ray RGB factor with gradients through the frozen SVRaster SH field."""
import numpy as np
import torch
import torch.nn.functional as F

from src.corner_ray_pose import camera_rays
from src.corner_scene import ray_intervals, sh_basis
from src.utils.activation_utils import shzero2rgb


def voxel_rgb(field, origin, rows, leaves):
    """Use upstream's camera-to-voxel direction and per-voxel SH layout."""
    model = field.model
    result = shzero2rgb(model.sh0.detach()[leaves])
    bands = (model.active_sh_degree + 1) ** 2 - 1
    if bands:
        direction = F.normalize(model.vox_center[leaves] - origin[rows], dim=1)
        basis = sh_basis(direction)[:, :bands]
        result = result + (basis[:, :, None] * model.shs.detach()[leaves, :bands]).sum(1)
    return result.clamp_min(0)


def render_sampled_rays(field, origin, direction, intervals, background=None):
    _, rows, leaves = intervals
    if not len(leaves):
        return origin * 0 + direction * 0 + (.5 if background is None else background), origin[:, 0] * 0
    _, weights, trans = field.quadrature(origin, direction, intervals)
    rgb = voxel_rgb(field, origin, rows, leaves)
    integral = origin.new_zeros(origin.shape).index_add(0, rows, weights.sum(1, keepdim=True) * rgb)
    return (integral + (.5 if background is None else background) * trans[:, None]).clamp(0, 1), 1 - trans


def pose_ray_jacobian(rotations, direction, origin_grad, direction_grad):
    """Chain world ray derivatives to a left increment of world-to-camera [rotation, translation]."""
    local_ray = (rotations @ direction.detach().unsqueeze(2)).squeeze(2)
    local_ray_grad = (rotations @ direction_grad.unsqueeze(2)).squeeze(2)
    translation = -(rotations @ origin_grad.unsqueeze(2)).squeeze(2)
    return torch.cat((-torch.linalg.cross(local_ray, local_ray_grad), translation), dim=1)


class SHPosePhoto:
    """Low-weight RGB factor on textured opaque rays. The map stays frozen during BA."""

    @torch.no_grad()
    def __init__(self, field, cameras, poses, depths, gray, intrinsics, rng, weight, rays_per_view=48,
                 background=None, render_fn=render_sampled_rays, ray_batch=None,pixel_candidates=None,pixel_weights=None,
                 sample_rendered_depth=False):
        self.field, self.intrinsics = field, intrinsics
        if pixel_weights is not None and pixel_candidates is None:
            raise ValueError('Pixel reliability requires explicit candidate pixels')
        self.background = background
        self.render_fn, self.ray_batch = render_fn, ray_batch
        self.scale = float(np.sqrt(weight) / .06)
        device = field.keys.device
        height, width = gray.shape[-2:]
        if pixel_candidates is None:
            if sample_rendered_depth:
                from src.render_depth_sampling import sample_depth_pixels
                pixels,candidate_valid,self.candidate_pixel_counts=sample_depth_pixels(
                    depths,rng,8*rays_per_view,border=2)
            else:
                pixels = rng.integers((2, 2), (width - 2, height - 2), size=(len(cameras), 8 * rays_per_view, 2))
            u, v = torch.as_tensor(pixels, device=device).unbind(-1)
            ids = torch.arange(len(cameras), device=device)[:, None]
            contrast = (gray[ids, v, u - 1] - gray[ids, v, u + 1]).abs()
            contrast += (gray[ids, v - 1, u] - gray[ids, v + 1, u]).abs()
            support = ((depths[ids, v, u] > 0) & (contrast > .035)).cpu().numpy()
            if sample_rendered_depth:support &= candidate_valid
        selected, targets, camera_ids = [], [], []
        ray_weights=[]
        for i, cam in enumerate(cameras):
            if pixel_candidates is None:
                xy = pixels[i, np.flatnonzero(support[i])[:rays_per_view]]
            else:
                xy=np.asarray(pixel_candidates[i],dtype=int).reshape(-1,2)
                u,v=torch.as_tensor(xy,device=device).unbind(1)
                contrast=(gray[i,v,u-1]-gray[i,v,u+1]).abs()+(gray[i,v-1,u]-gray[i,v+1,u]).abs()
                keep=(contrast>.035).cpu().numpy();xy=xy[keep]
                if pixel_weights is not None:ray_weights.append(np.asarray(pixel_weights[i])[keep])
            if len(xy):
                selected.append(xy)
                camera_ids.append(np.full(len(xy), i))
                targets.append(cam.image[:, xy[:, 1], xy[:, 0]].T)
        if not selected:
            raise ValueError('No opaque textured rays for the SH camera factor')
        self.pixels, self.ids = np.concatenate(selected), np.concatenate(camera_ids)
        self.targets = torch.cat(targets).to(device)
        world_origin, world_direction = self._rays(poses)
        supported = []
        for begin in range(0,len(self.ids),ray_batch or len(self.ids)):
            part = slice(begin,begin+(ray_batch or len(self.ids)))
            intervals = ray_intervals(field, world_origin[part], world_direction[part])
            _, opacity = self.render_fn(
                field, torch.as_tensor(world_origin[part], device=device, dtype=field.density.dtype),
                torch.as_tensor(world_direction[part], device=device, dtype=field.density.dtype), intervals,
                background=None if background is None else background[self.ids[part]],
            )
            supported.append((opacity > .94).cpu().numpy())
        keep = np.concatenate(supported)
        if pixel_candidates is not None:
            for camera in range(len(cameras)):
                ids=np.flatnonzero(keep&(self.ids==camera));keep[ids[rays_per_view:]]=False
        self.pixels, self.ids, self.targets = self.pixels[keep], self.ids[keep], self.targets[keep]
        if pixel_weights is not None:
            self.ray_weights=np.concatenate(ray_weights)[keep]
            self.normalization_scale=np.repeat(np.sqrt(self.ray_weights),3)
        if not len(self.ids):
            raise ValueError('No opaque textured rays for the SH camera factor')

    def _rays(self, poses):
        c2w = np.linalg.inv(poses)
        return camera_rays(c2w[self.ids], self.pixels[:, None], self.intrinsics)

    def evaluate(self, poses, jacobian):
        o, d = self._rays(poses)
        device = self.field.keys.device
        residuals, jacobians = [], []
        for begin in range(0,len(self.ids),self.ray_batch or len(self.ids)):
            part = slice(begin,begin+(self.ray_batch or len(self.ids)))
            intervals = ray_intervals(self.field,o[part],d[part])
            with torch.set_grad_enabled(jacobian):
                origin, direction = (torch.as_tensor(x,device=device,dtype=self.field.density.dtype)
                                     .requires_grad_(jacobian) for x in (o[part],d[part]))
                pred,_ = self.render_fn(self.field,origin,direction,intervals,
                    None if self.background is None else self.background[self.ids[part]])
                residuals.append((pred.detach()-self.targets[part]).flatten().cpu().numpy()*self.scale)
                if jacobian:
                    rotations = torch.as_tensor(poses[self.ids[part],:3,:3],dtype=origin.dtype,device=device)
                    channels = []
                    for color in range(3):
                        go,gd = torch.autograd.grad(pred[:,color].sum(),(origin,direction),retain_graph=color<2)
                        channels.append(pose_ray_jacobian(rotations,direction,go,gd))
                    jacobians.append(torch.stack(channels,dim=1).detach().reshape(-1,6).cpu().numpy()*self.scale)
        return np.concatenate(residuals),np.concatenate(jacobians) if jacobian else None,self.ids.repeat(3) if jacobian else None
