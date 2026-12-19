"""Display metric surface ranges and GGS-style world-space SVRaster normals."""
import math

import cv2
import torch


DISPLAY_RANGE_M = 30.


def display_surface(camera, depth, supported):
    """Convert optical-axis depth to camera-to-surface distance in metres."""
    distance = depth * camera.compute_rd(device=depth.device).norm(dim=0)
    valid = supported & torch.isfinite(distance) & (distance > 0) & (distance <= DISPLAY_RANGE_M)
    return distance, valid


def range_bgr(distance, valid):
    scalar = (distance.clamp(.5, DISPLAY_RANGE_M) / .5).log() / math.log(DISPLAY_RANGE_M / .5)
    color = cv2.applyColorMap((scalar * 255).byte().cpu().numpy(), cv2.COLORMAP_TURBO)
    color[~valid.cpu().numpy()] = 0
    return color


def _world_normal_rgb(normal, valid):
    rgb = (0.5 * normal + 0.5).clamp(0, 1)
    return torch.where(valid & torch.isfinite(normal).all(dim=0), rgb, 0.)


def rendered_normal_rgb(camera, package, valid):
    # SVRaster sums opacity-weighted world-space density gradients. GGS's
    # rasterizer displays a camera-facing mean normal, divided by hit opacity.
    normal = package["normal"]
    opacity = (1 - package["T"][0]).clamp(0, 1)
    rays = camera.compute_rd(device=normal.device)
    normal = torch.where((normal * rays).sum(dim=0) > 0, -normal, normal)
    return _world_normal_rgb(normal / opacity.clamp_min(1e-8), valid & (opacity > 0))


def median_normal_rgb(camera, package, valid):
    depth = package["depth"][2]
    # SVRaster takes dx cross dy in world space. GGS displays dy cross dx.
    normal = -camera.depth2normal(torch.where(valid, depth, 0.))
    return depth_normal_rgb(normal, valid, 1 - package["T"][0])


def depth_normal_rgb(normal, valid, opacity):
    """Encode camera-facing world normals from a centered depth stencil."""
    interior = torch.zeros_like(valid)
    interior[1:-1, 1:-1] = (valid[1:-1, 1:-1] & valid[:-2, 1:-1] & valid[2:, 1:-1]
                            & valid[1:-1, :-2] & valid[1:-1, 2:])
    return _world_normal_rgb(normal * opacity.clamp(0, 1), interior)
