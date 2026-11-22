"""Shared corner SH on the native GeoSVR CUDA tile renderer and BA rays."""
import torch
import torch.nn.functional as F
import svraster_cuda

from src.sparse_voxel_model import SparseVoxelModel
from src.sparse_voxel_gears.adaptive import subdivide_by_interp
from src.corner_scene import sh_basis
from src.utils.activation_utils import rgb2shzero, shzero2rgb


class CornerSparseVoxelModel(SparseVoxelModel):
    color_layout = 'corner'
    corner_color_names = ('_sh0','_shs')

    def __init__(self,cfg_model):
        super().__init__(cfg_model)
        if self.vox_geo_mode != 'triinterp1':
            raise ValueError('Corner SH currently requires triinterp1 midpoint quadrature')
        self.per_voxel_param_lst = ['_subdiv_p']
        self.grid_pts_param_lst = ['_geo_grid_pts','_sh0','_shs']

    @torch.no_grad()
    def model_init(self,bounding,cfg_init,cameras=None):
        super().model_init(bounding,cfg_init,cameras)
        self._sh0 = rgb2shzero(torch.full((self.num_grid_pts,3),cfg_init.sh0_init,device='cuda')).requires_grad_()
        self._shs = torch.full((self.num_grid_pts,(self.max_sh_degree+1)**2-1,3),
            cfg_init.shs_init,device='cuda').requires_grad_()

    def load(self,path):
        super().load(path)
        if getattr(self,'loaded_color_layout','voxel') != 'corner':
            raise ValueError('Expected corner-SH checkpoint; cannot silently reinterpret voxel SH')
        if len(self._sh0) != self.num_grid_pts or len(self._shs) != self.num_grid_pts:
            raise ValueError('Corner SH and native corner index table disagree')

    def vox_fn(self,idx,cam_pos,color_mode=None,viewdir=None):
        if color_mode not in (None,'sh') and not color_mode.startswith('sh'):
            return super().vox_fn(idx,cam_pos,color_mode,viewdir)
        degree = self.active_sh_degree if color_mode in (None,'sh') else int(color_mode[2:])
        corners = self.vox_key[idx].flatten().unique()
        corner_rgb = svraster_cuda.renderer.SH_eval.apply(degree,corners,self.grid_pts_xyz,
            cam_pos,viewdir,self.sh0,self.shs)
        rgb = svraster_cuda.renderer.GatherFeatParams.apply(self.vox_key,idx,corner_rgb)
        geo = (self.frozen_vox_geo if hasattr(self,'frozen_vox_geo') else
            svraster_cuda.renderer.GatherGeoParams.apply(self.vox_geo_mode,self.vox_key,
                self.vox_size_inv,idx,self._geo_grid_pts))
        return dict(geos=geo,rgbs=rgb.reshape(self.num_voxels,24),subdiv_p=self._subdiv_p)

    @torch.no_grad()
    def _update_grid(self,kept_idx,subdivide_idx=None,save_gpu=False):
        old_keys = self.vox_key
        for name in self.corner_color_names:
            getattr(self,name).grad = None
        colors = {name:getattr(self,name).detach() for name in self.corner_color_names}
        grid_parameters = self.grid_pts_param_lst
        self.grid_pts_param_lst = ['_geo_grid_pts']
        try:
            if subdivide_idx is None:
                super()._prune_grid_pts_parameters(kept_idx)
            else:
                super()._subdivide_grid_pts_parameters(kept_idx,subdivide_idx,save_gpu=save_gpu)
        finally:
            self.grid_pts_param_lst = grid_parameters
        # Stream channels and parent cells: avoid expanding all SH into N*8*48 floats.
        counts = self.vox_key.flatten().bincount(minlength=self.num_grid_pts).clamp_min(1)[:,None]
        for name,original in colors.items():
            flat = original.flatten(1)
            updated = flat.new_empty((self.num_grid_pts,flat.shape[1]))
            for channel in range(0,flat.shape[1],3):
                accumulated = flat.new_zeros((self.num_grid_pts,3))
                for begin in range(0,len(kept_idx),32768):
                    end = min(begin+32768,len(kept_idx))
                    values = flat[old_keys[kept_idx[begin:end]],channel:channel+3]
                    accumulated.index_add_(0,self.vox_key[begin:end].flatten(),values.reshape(-1,3))
                if subdivide_idx is not None:
                    for begin in range(0,len(subdivide_idx),4096):
                        end = min(begin+4096,len(subdivide_idx))
                        values = flat[old_keys[subdivide_idx[begin:end]],channel:channel+3]
                        children = subdivide_by_interp(values)
                        keys = self.vox_key[len(kept_idx)+8*begin:len(kept_idx)+8*end]
                        accumulated.index_add_(0,keys.flatten(),children.reshape(-1,3))
                updated[:,channel:channel+3] = accumulated/counts
            setattr(self,name,updated.reshape(self.num_grid_pts,*original.shape[1:]).requires_grad_())
            del updated,accumulated

    def _prune_grid_pts_parameters(self,kept_idx):
        self._update_grid(kept_idx)

    def _subdivide_grid_pts_parameters(self,kept_idx,subdivide_idx,save_gpu=False,reset_optim=False):
        self._update_grid(kept_idx,subdivide_idx,save_gpu)


def render_corner_sampled_rays(field,origin,direction,intervals,background=None):
    """Differentiable midpoint color interpolation, matching the native tile path."""
    _,rows,leaves = intervals
    if not len(leaves):
        return origin*0+direction*0+(.5 if background is None else background),origin[:,0]*0
    if field.samples != 1:
        raise ValueError('Corner SH requires one midpoint sample per voxel')
    interp,weights,trans = field.quadrature(origin,direction,intervals)
    keys = field.keys[leaves]
    model = field.model
    rgb = shzero2rgb(model.sh0.detach()[keys])
    bands = (model.active_sh_degree+1)**2-1
    if bands:
        xyz = model.grid_pts_xyz[keys]
        view = F.normalize(xyz-origin[rows,None],dim=-1)
        basis = sh_basis(view)[...,:bands]
        rgb = rgb+(basis[...,None]*model.shs.detach()[keys,:bands]).sum(-2)
    rgb = (interp[:,0,:,None]*rgb.clamp_min(0)).sum(1)
    contribution = weights.sum(1,keepdim=True)*rgb
    integral = origin.new_zeros(origin.shape).index_add(0,rows,contribution)
    return (integral+(.5 if background is None else background)*trans[:,None]).clamp(0,1),1-trans
