"""Interpolate SH0 on ancestor cells while retaining fine density quadrature."""
import torch
from src.lidar_ray_loss import trilinear_weights


class CoarseColorGrid:
    def __init__(self, geometry, levels):
        if not isinstance(levels, int) or not 0 < levels < geometry.max_level:
            raise ValueError("Invalid parent level for coarse colors")
        self.geometry = geometry
        self.color_level = geometry.max_level - levels
        device = geometry.minimum.device
        root = torch.as_tensor(geometry.root_min, device=device, dtype=torch.float64)
        self.color_size = geometry.extent / (1 << self.color_level)
        # Mixed-depth octrees use the parent of each individual leaf.
        # Encode shared vertices in units of the finest color-cell edge.
        units = (geometry.size.double() * (1 << levels) / self.color_size).round().long()
        if torch.any((units < 1) | (units > (1 << self.color_level)) | ((units & (units - 1)) != 0)):
            raise ValueError("Invalid octree leaf size")
        centers = geometry.minimum.double() + 0.5 * geometry.size.double()
        cells = torch.floor((centers - root) / (self.color_size * units)).long() * units
        self.color_min = (root + cells * self.color_size).to(geometry.minimum.dtype)
        self.color_sizes = (self.color_size * units.double()).to(geometry.minimum.dtype)
        bits = (torch.arange(8, device=device)[:, None] >>
                torch.arange(2, -1, -1, device=device)) & 1
        stride = (1 << self.color_level) + 1
        xyz = cells[:, None] + bits * units[:, None]
        codes = (xyz[..., 0] * stride + xyz[..., 1]) * stride + xyz[..., 2]
        corners, self.keys = torch.unique(codes, return_inverse=True)
        self.color_count = len(corners)

    def __getattr__(self, name):
        return getattr(self.geometry, name)

    def quadrature(self, origin, direction, intervals):
        _, rows, leaves = intervals
        weights, trans, t = self.geometry.quadrature(
            origin, direction, intervals, return_distances=True
        )
        points = origin[rows, None] + t[..., None] * direction[rows, None]
        coordinates = (points - self.color_min[leaves, None]) / self.color_sizes[leaves, None]
        return trilinear_weights(coordinates), weights, trans
