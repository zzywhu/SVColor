"""GPU checks for corner SH tile rendering, color/pose gradients and topology changes."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from src.config import cfg
from src.cameras import Camera
from src.geosvr_corner import CornerSparseVoxelModel, render_corner_sampled_rays
from src.corner_ray_pose import SH0RayField, camera_rays
from src.corner_scene import ray_intervals
from src.pose_solver import left_increment
from src.sh_pose_photo import pose_ray_jacobian
from src.utils import octree_utils
from src.utils.activation_utils import rgb2shzero,shzero2rgb
from svraster_cuda.meta import MAX_NUM_LEVELS


def coefficients(xyz,mixed=False):
    rgb = .4 + xyz*xyz.new_tensor([.08,.06,.035])
    if mixed:
        rgb[:,0] = .25+1.2*xyz[:,0]  # Exercise clamping after interpolation.
    sh0 = rgb2shzero(rgb)
    shs = .002*(xyz[:,None]+.2)*torch.arange(1,16,device=xyz.device)[None,:,None]
    return sh0,shs


def small_model(mixed=False):
    options = cfg.model.clone()
    options.black_background = True
    options.ss = 1.
    model_type = CornerSparseVoxelModel
    if mixed:
        from src.geosvr_mixed import MixedSparseVoxelModel
        model_type = MixedSparseVoxelModel
    model = model_type(options)
    model.scene_center = torch.tensor([0.,0.,3.],device='cuda')
    model.scene_extent = torch.tensor(2.,device='cuda')
    model.inside_extent = model.scene_extent.clone()
    model.octpath = (torch.arange(8,device='cuda',dtype=torch.int64) << (3*(MAX_NUM_LEVELS-1)))[:,None]
    model.octlevel = torch.ones(8,1,device='cuda',dtype=torch.int8)
    model.vox_center,model.vox_size = octree_utils.octpath_decoding(model.octpath,model.octlevel,model.scene_center,model.scene_extent)
    model.grid_pts_key,model.vox_key = octree_utils.build_grid_pts_link(model.octpath,model.octlevel)
    xyz = model.grid_pts_xyz
    model._geo_grid_pts = (-4.+.1*xyz[:,2:3]).requires_grad_()
    model._sh0 = coefficients(xyz,mixed)[0].contiguous().requires_grad_()
    model._shs = coefficients(model.vox_center if mixed else xyz)[1].contiguous().requires_grad_()
    model._subdiv_p = torch.ones(8,1,device='cuda',requires_grad=True)
    model.subdiv_meta = torch.zeros_like(model._subdiv_p)
    model.bg_color = torch.zeros(3,device='cuda')
    model.n_samp_per_vox = 1
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--color-layout',choices=('corner','corner_sh0'),default='corner')
    args = parser.parse_args()
    mixed = args.color_layout=='corner_sh0'
    model = small_model(mixed)
    render_rays = render_corner_sampled_rays
    if mixed:
        from src.geosvr_mixed import render_mixed_sampled_rays
        render_rays = render_mixed_sampled_rays
    pose = np.eye(4)
    fov = 2*np.arctan(48/80)
    camera = Camera('test',pose,fov,fov,.5,.5,np.eye(3),np.zeros(3),image=torch.zeros(3,48,48))
    k = np.array([[40.,0.,23.5],[0.,40.,23.5],[0.,0.,1.]])
    xy = np.array([[20,19],[21,21],[26,23],[27,28],[28,22]])
    package = model.render(camera,ss=1.,output_depth=True,output_normal=True,output_T=True)
    field = SH0RayField(model,near=.02,far=40.)
    o,d = camera_rays(np.linalg.inv(pose)[None],xy[None],k)
    intervals = ray_intervals(field,o,d)
    origin,direction = [torch.tensor(a,dtype=torch.float32,device='cuda',requires_grad=True) for a in (o,d)]
    rgb,opacity = render_rays(field,origin,direction,intervals,0.)
    native = package['color'][:,xy[:,1],xy[:,0]].T
    parity = float((rgb.detach()-native.detach()).abs().max())
    assert parity < 3e-5,parity
    jac = []
    for channel in range(3):
        go,gd = torch.autograd.grad(rgb[:,channel].sum(),(origin,direction),retain_graph=channel<2)
        jac.append(pose_ray_jacobian(torch.eye(3,device='cuda').expand(len(xy),-1,-1),direction,go,gd))
    analytic = torch.stack(jac,1).detach().cpu().numpy()
    eps = 1e-4
    finite = []
    for axis in np.eye(6):
        predictions = []
        for sign in (-1,1):
            p = left_increment(pose,sign*eps*axis)
            oo,dd = camera_rays(np.linalg.inv(p)[None],xy[None],k)
            ii = ray_intervals(field,oo,dd)
            with torch.no_grad():
                value,_ = render_rays(field,*[torch.tensor(a,dtype=torch.float32,device='cuda') for a in (oo,dd)],ii,0.)
            predictions.append(value.cpu().numpy())
        finite.append((predictions[1]-predictions[0])/(2*eps))
    pose_error = float(np.max(np.abs(analytic-np.stack(finite,-1))))
    assert pose_error < .003,pose_error
    spatial_check = None
    if mixed:
        # Isolate the new DC spatial path: stop opacity gradients and omit
        # higher SH, leaving only corner interpolation -> ray -> pose.
        interp,weights,_ = field.quadrature(origin,direction,intervals)
        _,rows,leaves = intervals
        dc = shzero2rgb(model.sh0.detach()[field.keys[leaves]])
        color = (interp[:,0,:,None]*dc).sum(1).clamp_min(0)
        spatial = origin.new_zeros(origin.shape).index_add(
            0,rows,weights.detach().sum(1,keepdim=True)*color)
        go,gd = torch.autograd.grad(spatial.sum(),(origin,direction))
        dc_pose = pose_ray_jacobian(torch.eye(3,device='cuda').expand(len(xy),-1,-1),direction,go,gd)
        spatial_check = dict(opacity_gradients=False,higher_sh=False,
            translation_l2=float(dc_pose[:,3:].norm()),rotation_l2=float(dc_pose[:,:3].norm()))
        assert spatial_check['translation_l2'] > 1e-5,spatial_check
    # Native full-image backward reaches both SH0 and higher SH at shared vertices.
    loss = package['color'][:,xy[:,1],xy[:,0]].sum()
    loss.backward()
    assert model._sh0.grad.abs().sum()>0 and model._shs.grad.abs().sum()>0
    assert model._geo_grid_pts.grad.abs().sum()>0
    assert torch.isfinite(model._subdiv_p.grad).all() and model._subdiv_p.grad.sum()>0
    parameter_errors = {}
    for name in ('_sh0','_shs','_geo_grid_pts'):
        parameter = getattr(model,name)
        index = int(parameter.grad.abs().flatten().argmax())
        expected = float(parameter.grad.flatten()[index])
        value = float(parameter.detach().flatten()[index])
        samples = []
        for sign in (-1,1):
            with torch.no_grad():
                parameter.flatten()[index] = value+sign*.001
                samples.append(float(model.render(camera,ss=1.)['color'][:,xy[:,1],xy[:,0]].sum()))
        with torch.no_grad():
            parameter.flatten()[index] = value
        measured = (samples[1]-samples[0])/.002
        parameter_errors[name] = abs(measured-expected)
        assert abs(measured-expected) < .002,(name,measured,expected)
    model.optimizer_init(cfg.optimizer)
    before = model.num_voxels
    old_higher = model._shs.detach().clone()
    model.subdividing(torch.tensor([True,False,False,False,False,False,False,False],device='cuda'))
    assert model.num_voxels == before+7
    expected_higher = torch.cat((old_higher[1:],old_higher[:1].expand(8,-1,-1))) if mixed else coefficients(model.grid_pts_xyz)[1]
    for actual,expected in zip((model._sh0,model._shs),(coefficients(model.grid_pts_xyz,mixed)[0],expected_higher)):
        torch.testing.assert_close(actual,expected,atol=2e-6,rtol=1e-5)
    model.pruning(torch.arange(model.num_voxels,device='cuda')==model.num_voxels-1)
    expected_higher = expected_higher[:-1] if mixed else coefficients(model.grid_pts_xyz)[1]
    for actual,expected in zip((model._sh0,model._shs),(coefficients(model.grid_pts_xyz,mixed)[0],expected_higher)):
        torch.testing.assert_close(actual,expected,atol=2e-6,rtol=1e-5)
    for group in model.optimizer.param_groups:
        assert group['params'][0] is getattr(model,group['name'])
    with TemporaryDirectory(prefix='geosvr_corner_check_') as work:
        checkpoint = str(Path(work)/'corner.pt')
        model.save(checkpoint)
        restored = type(model)(cfg.model)
        restored.load(checkpoint)
        torch.testing.assert_close(restored._sh0,model._sh0)
        torch.testing.assert_close(restored._shs,model._shs)
    report = dict(status='passed',color_layout=args.color_layout,native_vs_ray_max_rgb_error=parity,pose_jacobian_max_error=pose_error,
        isolated_sh0_spatial_pose_gradient=spatial_check,
        cuda_parameter_gradient_abs_errors=parameter_errors,
        subdivision_inheritance='Corner SH0 interpolated, voxel higher SH copied to children' if mixed else 'All corner SH bands interpolated',
        pruning_and_optimizer='passed',checkpoint_reload='passed')
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__ == '__main__':
    main()
