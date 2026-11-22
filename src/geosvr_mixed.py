"""Vertex-interpolated SH0 with per-voxel higher SH on native GeoSVR tiles."""
import torch
import torch.nn.functional as F

from src.geosvr_corner import CornerSparseVoxelModel
from src.sparse_voxel_model import SparseVoxelModel
from src.corner_scene import sh_basis
from src.utils.activation_utils import rgb2shzero,shzero2rgb


class MixedSparseVoxelModel(CornerSparseVoxelModel):
    color_layout = 'corner_sh0'
    corner_color_names = ('_sh0',)

    def __init__(self,cfg_model):
        super().__init__(cfg_model)
        self.per_voxel_param_lst = ['_shs','_subdiv_p']
        self.grid_pts_param_lst = ['_geo_grid_pts','_sh0']

    @torch.no_grad()
    def model_init(self,bounding,cfg_init,cameras=None):
        SparseVoxelModel.model_init(self,bounding,cfg_init,cameras)
        self._sh0 = rgb2shzero(torch.full((self.num_grid_pts,3),cfg_init.sh0_init,device='cuda')).requires_grad_()

    def load(self,path):
        SparseVoxelModel.load(self,path)
        if getattr(self,'loaded_color_layout','voxel') != self.color_layout:
            raise ValueError('Expected corner-SH0 / voxel-higher-SH checkpoint')
        if len(self._sh0)!=self.num_grid_pts or len(self._shs)!=self.num_voxels:
            raise ValueError('Mixed SH parameter sizes disagree with octree layout')

    def vox_fn(self,idx,cam_pos,color_mode=None,viewdir=None):
        if color_mode not in (None,'sh') and not color_mode.startswith('sh'):
            return SparseVoxelModel.vox_fn(self,idx,cam_pos,color_mode,viewdir)
        degree = self.active_sh_degree if color_mode in (None,'sh') else int(color_mode[2:])
        bands = (degree+1)**2-1
        # Evaluate the directional term once per visible voxel, shared by its
        # eight DC corners. Clamp only after interpolation in the CUDA sample.
        values = shzero2rgb(self.sh0[self.vox_key[idx]])
        if bands:
            view = F.normalize(self.vox_center[idx]-cam_pos,dim=-1) if viewdir is None else viewdir[idx]
            higher = (sh_basis(view)[:,:bands,None]*self.shs[idx,:bands]).sum(1)
            values = values+higher[:,None]
        rgb = values.new_empty((self.num_voxels,24)).index_copy(0,idx,values.reshape(-1,24))
        if hasattr(self,'frozen_vox_geo'):
            geo = self.frozen_vox_geo
        else:
            import svraster_cuda
            geo = svraster_cuda.renderer.GatherGeoParams.apply(self.vox_geo_mode,self.vox_key,
                self.vox_size_inv,idx,self._geo_grid_pts)
        return dict(geos=geo,rgbs=rgb,subdiv_p=self._subdiv_p)


def render_mixed_sampled_rays(field,origin,direction,intervals,background=None):
    """Midpoint SH0 interpolation plus constant per-voxel directional shading."""
    _,rows,leaves = intervals
    if not len(leaves):
        return origin*0+direction*0+(.5 if background is None else background),origin[:,0]*0
    if field.samples!=1:
        raise ValueError('Mixed SH currently requires triinterp1')
    interp,weights,trans = field.quadrature(origin,direction,intervals)
    model = field.model
    dc = shzero2rgb(model.sh0.detach()[field.keys[leaves]])
    rgb = (interp[:,0,:,None]*dc).sum(1)
    bands = (model.active_sh_degree+1)**2-1
    if bands:
        view = F.normalize(model.vox_center[leaves]-origin[rows],dim=-1)
        rgb = rgb+(sh_basis(view)[:,:bands,None]*model.shs.detach()[leaves,:bands]).sum(1)
    contribution = weights.sum(1,keepdim=True)*rgb.clamp_min(0)
    color = origin.new_zeros(origin.shape).index_add(0,rows,contribution)
    return (color+(.5 if background is None else background)*trans[:,None]).clamp(0,1),1-trans
