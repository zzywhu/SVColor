"""Geometry feedback for SVColor using GeoSVR's surface and multi-view constraints.

Surface rectification follows Fictionarry/GeoSVR commit
44bf7e74471e4cbeb2a11a7f86870208a2861bd1 in cuda/src/backward.cu.
The near-field masking and sampled differentiable plane warping adapt the
multi-view constraint to jointly estimated cameras and metric LiDAR supervision.
"""
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class GeometrySettings:
    mode: str = 'off'
    start: int = 4000
    ramp_steps: int = 2000
    every: int = 4
    normal_weight: float = .001
    rectify_weight: float = 1e-6
    ncc_weight: float = .01
    depth_weight: float = .01
    patches: int = 512
    max_depth: float = 30.


def sample_map(image, pixels):
    height, width = image.shape[-2:]
    grid = pixels * pixels.new_tensor([2 / (width - 1), 2 / (height - 1)]) - 1
    return F.grid_sample(image[None], grid[None], align_corners=True)[0]


def local_rays(camera, pixels):
    fx = camera.image_width / (2 * camera.tanfovx)
    fy = camera.image_height / (2 * camera.tanfovy)
    return torch.stack(((pixels[..., 0] + .5 - camera.cx) / fx,
                        (pixels[..., 1] + .5 - camera.cy) / fy,
                        torch.ones_like(pixels[..., 0])), dim=-1)


def project(camera, points):
    local = points @ camera.w2c[:3, :3].T + camera.w2c[:3, 3]
    z = local[..., 2]
    fx = camera.image_width / (2 * camera.tanfovx)
    fy = camera.image_height / (2 * camera.tanfovy)
    uv = local[..., :2] / z.clamp_min(1e-5)[..., None]
    return uv * uv.new_tensor([fx, fy]) + uv.new_tensor([camera.cx - .5, camera.cy - .5]), z


def normalized_depth(package):
    opacity = 1 - package['T'][0]
    return package['depth'][0] / opacity.clamp_min(1e-5), opacity


class GeometryRegularizer:
    def __init__(self, settings, cameras):
        if cameras[0].w2c.is_cuda:
            from svraster_cuda import _C

            if not getattr(_C, 'GEOSVR_RECTIFICATION', False):
                raise RuntimeError('Rebuild the GeoSVR CUDA extension with pip install ./cuda --no-build-isolation')
        self.settings = settings
        self.cameras = cameras
        self.lookup = {camera.image_name: i for i, camera in enumerate(cameras)}
        self.generator = torch.Generator(device=cameras[0].w2c.device).manual_seed(8273)
        self.gray = {}
        self.metrics = {}

    def ramp(self, iteration):
        return max(0., min(1., (iteration - self.settings.start) / self.settings.ramp_steps))

    def configure_render(self, options, iteration):
        options['lambda_ascending'] = -self.settings.rectify_weight * self.ramp(iteration)
        if self.ramp(iteration) and iteration % self.settings.every == 0:
            options.update(output_depth=True, output_normal=True, output_T=True)

    def grayscale(self, camera):
        if camera.image_name not in self.gray:
            # Keep room for topology changes near the ten-million-voxel budget.
            if len(self.gray) >= 4:
                self.gray.clear()
            rgb = camera.image.to(camera.w2c.device)
            self.gray[camera.image_name] = (.299 * rgb[0] + .587 * rgb[1] + .114 * rgb[2])[None]
        return self.gray[camera.image_name]

    def loss(self, model, camera, package, iteration):
        settings = self.settings
        zero = package['color'].sum() * 0
        scale = self.ramp(iteration)
        if not scale or iteration % settings.every:
            return zero
        depth, opacity = normalized_depth(package)
        valid = ((opacity > .9) & (depth > .5) & (depth < settings.max_depth)).detach()
        derived = camera.depth2normal(depth)
        normal = F.normalize(package['normal'], dim=0)
        neighborhood = torch.zeros_like(valid)
        neighborhood[1:-1, 1:-1] = (valid[1:-1, 1:-1] & valid[2:, 1:-1] & valid[:-2, 1:-1]
                                    & valid[1:-1, 2:] & valid[1:-1, :-2])
        # Exclude depth discontinuities from local plane consistency.
        spread = F.max_pool2d(depth[None, None], 3, 1, 1)[0, 0]
        spread += F.max_pool2d(-depth[None, None], 3, 1, 1)[0, 0]
        neighborhood &= (spread < .1 + .02 * depth).detach()
        normal_error = 1 - (derived * normal).sum(0).clamp(-1, 1)
        normal_loss = normal_error[neighborhood].mean() if neighborhood.any() else zero
        self.metrics = dict(normal_pixels=int(neighborhood.sum()), normal_loss=float(normal_loss.detach()),
                            rectification_weight=settings.rectify_weight * scale, patches=0)
        loss = settings.normal_weight * normal_loss
        if settings.mode == 'multiview':
            loss = loss + self.multiview(model, camera, depth, normal, neighborhood, iteration)
        return scale * settings.every * loss

    def multiview(self, model, camera, depth, normal, valid, iteration):
        settings = self.settings
        zero = depth.sum() * 0
        height, width = depth.shape
        center_mask = valid.clone()
        center_mask[:4] = False
        center_mask[-4:] = False
        center_mask[:, :4] = False
        center_mask[:, -4:] = False
        coords = center_mask.nonzero()
        if not len(coords):
            return zero
        order = torch.randperm(len(coords), generator=self.generator, device=depth.device)[:settings.patches]
        v, u = coords[order].unbind(1)
        pixels = torch.stack((u, v), -1).to(depth.dtype)
        index = self.lookup[camera.image_name]
        offset = (1, -1, 3, -3, 6, -6)[(iteration // settings.every) % 6]
        other_index = max(0, min(len(self.cameras) - 1, index + offset))
        if other_index == index:
            other_index = index - 1 if index else 1
        other = self.cameras[other_index]
        with torch.no_grad():
            target_package = model.render(other, ss=1., output_depth=True, output_T=True)
            target_depth, target_opacity = normalized_depth(target_package)
        ray = local_rays(camera, pixels) @ camera.c2w[:3, :3].T
        point = camera.position + depth[v, u, None] * ray
        uv, z = project(other, point)
        neighbor_depth = sample_map(target_depth[None], uv[:, None])[:, :, 0].squeeze(0)
        neighbor_opacity = sample_map(target_opacity[None], uv[:, None])[:, :, 0].squeeze(0)
        inside = ((uv > 4) & (uv < uv.new_tensor([width - 5, height - 5]))).all(1)
        visible = (inside & (z > .5) & (neighbor_opacity > .9) &
                   ((z - neighbor_depth).abs() < .12 + .02 * z)).detach()

        offsets = torch.cartesian_prod(torch.arange(-3, 4, device=depth.device),
                                       torch.arange(-3, 4, device=depth.device)).to(depth.dtype)
        source_pixels = pixels[:, None] + offsets[None]
        world_rays = local_rays(camera, source_pixels) @ camera.c2w[:3, :3].T
        n = normal[:, v, u].T
        denominator = (world_rays * n[:, None]).sum(-1)
        safe = torch.where(denominator.abs() < 1e-4, torch.full_like(denominator, 1e-4), denominator)
        distance = ((point - camera.position) * n).sum(-1)[:, None] / safe
        plane_points = camera.position + world_rays * distance[..., None]
        warp, warp_z = project(other, plane_points)
        patches_valid = ((warp > 0) & (warp < warp.new_tensor([width - 1, height - 1]))).all((1, 2))
        patches_valid &= (warp_z > .5).all(1) & (distance > 0).all(1)
        source = sample_map(self.grayscale(camera), source_pixels)[0]
        target = sample_map(self.grayscale(other), warp)[0]
        source = source - source.mean(1, keepdim=True)
        target = target - target.mean(1, keepdim=True)
        var_source, var_target = source.square().mean(1), target.square().mean(1)
        keep = (visible & patches_valid & (var_source > 1e-4) & (var_target > 1e-4)).detach()
        if not keep.any():
            return zero
        ncc = (source * target).mean(1) / (var_source * var_target).clamp_min(1e-10).sqrt()
        confidence = torch.exp(-(z - neighbor_depth).abs() / (.05 + .01 * z)).detach()
        photo = (confidence[keep] * (1 - ncc[keep].clamp(-1, 1))).mean()
        metric = F.smooth_l1_loss(z[keep] / neighbor_depth[keep].clamp_min(.5),
                                 torch.ones_like(z[keep]), beta=.02)
        self.metrics.update(patches=int(keep.sum()), ncc_loss=float(photo.detach()),
                            depth_loss=float(metric.detach()))
        return settings.ncc_weight * photo + settings.depth_weight * metric
