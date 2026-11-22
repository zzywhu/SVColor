"""A coarse RGB volume behind the LiDAR-supported octree."""
import numpy as np
import torch

from src.corner_ray_pose import SH0RayField
from src.sparse_voxel_model import SparseVoxelModel


class FarVoxels:
    min_range = 12.0
    max_range = 120.0
    samples_per_cell = 2

    def __init__(self, near_model):
        extent = max(256.0, 2 ** np.ceil(np.log2(near_model.scene_extent.item() + 64)))
        level = 5
        grid = np.indices((2**level,) * 3).reshape(3, -1).T
        octants = np.indices((2,) * 3).reshape(3, -1).T
        cells, levels = [], []
        # Two finer shells around the capture, with coarse cells out to the skyline.
        for radius in (64, 32, 0):
            side = extent / (2**level)
            centers = (grid + .5) * side - extent / 2
            split = np.max(np.abs(centers), axis=1) < radius
            cells.append(grid[~split])
            levels.append(np.full((len(cells[-1]), 1), level, dtype=np.int8))
            grid = (2 * grid[split, None] + octants).reshape(-1, 3)
            level += 1

        self.model = SparseVoxelModel(n_samp_per_vox=self.samples_per_cell, sh_degree=0)
        self.model.ijkl_init(
            near_model.scene_center,
            extent,
            torch.from_numpy(np.concatenate(cells)).cuda(),
            torch.from_numpy(np.concatenate(levels)).cuda(),
            density=-10.5,
        )
        self.model.active_sh_degree = 0
        self.model._corner_sh0 = torch.zeros(
            (self.model.num_grid_pts, 3), device="cuda", requires_grad=True
        )
        self.field = SH0RayField(self.model, far=self.max_range)

    def optimizer(self):
        return torch.optim.Adam([
            dict(params=[self.model._geo_grid_pts], lr=0.005),
            dict(params=[self.model._corner_sh0], lr=0.01),
        ])

    def state_dict(self):
        names = ("scene_center", "scene_extent", "inside_extent", "octpath", "octlevel",
                 "_geo_grid_pts", "_corner_sh0")
        return {name: getattr(self.model, name).detach().cpu() for name in names}

    @classmethod
    def from_state_dict(cls, state):
        obj = cls.__new__(cls)
        obj.model = SparseVoxelModel(n_samp_per_vox=cls.samples_per_cell, sh_degree=0)
        for name, value in state.items():
            setattr(obj.model, name, value.cuda())
        obj.model._geo_grid_pts.requires_grad_()
        obj.model._corner_sh0.requires_grad_()
        obj.model._shs = obj.model._geo_grid_pts.new_empty((0, 0, 3))
        obj.field = SH0RayField(obj.model, far=cls.max_range)
        return obj
