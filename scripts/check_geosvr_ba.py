"""Check GeoSVR camera caches, native ray parity, SH pose and LiDAR gradients.

Run with the GeoSVR CUDA/src paths before the repository root on PYTHONPATH.
Finite differences here only validate the analytic Jacobian; training never uses them.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from scripts.patch_geosvr import hooks, strip_hooks, UPSTREAM
from src.config import cfg
from src.dataloader.data_pack import DataPack
from src.geosvr_ba import GeoSVColor, depth_and_background, set_camera_pose
from src.corner_ray_pose import SH0RayField, camera_rays
from src.corner_scene import ray_intervals
from src.sh_pose_photo import render_sampled_rays, pose_ray_jacobian
from src.sparse_voxel_model import SparseVoxelModel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    root = args.run.resolve()
    original = (UPSTREAM/'train.py').read_text()
    assert strip_hooks(hooks(original)) == original
    cfg.merge_from_file(str(root/'geosvr/config.yaml'))
    pack = DataPack(cfg.data, cfg.model.white_background)
    scene = GeoSVColor.from_file(root/'hooks.json')
    scene.initialize(pack)
    model = SparseVoxelModel(cfg.model)
    iteration = json.loads((root/'run.json').read_text())['final_iteration']
    model.load_iteration(iteration)
    scene.bind_model(model)
    cam = list(pack.get_train_cameras())[0]
    pose = cam.w2c.cpu().numpy().copy()
    perturbed = pose.copy()
    perturbed[:3, 3] += [.01, -.02, .03]
    set_camera_pose(cam, perturbed)
    np.testing.assert_allclose(cam.c2w.cpu(), np.linalg.inv(perturbed), atol=2e-5)
    np.testing.assert_allclose(cam.world_view_transform.cpu(), perturbed.T, atol=1e-7)
    np.testing.assert_allclose(cam.R.T, perturbed[:3, :3], atol=1e-7)
    np.testing.assert_allclose(cam.T, perturbed[:3, 3], atol=1e-7)
    np.testing.assert_allclose(cam.camera_center.cpu(), np.linalg.inv(perturbed)[:3, 3], atol=2e-5)
    set_camera_pose(cam, pose)
    with torch.no_grad():
        depth, background = depth_and_background(model, cam)
        package = model.render(cam, ss=1., output_T=True)
    rng = np.random.default_rng(390)
    y, x = np.where((depth > 0).cpu().numpy())
    chosen = rng.choice(len(x), min(1024, len(x)), replace=False)
    xy = np.stack((x[chosen], y[chosen]), 1)
    field = SH0RayField(model, near=.02, far=40.)
    c2w = np.linalg.inv(pose)[None]
    o, d = camera_rays(c2w, xy[None], scene.intrinsics)
    intervals = ray_intervals(field, o, d)
    origin, direction = [torch.tensor(a, dtype=torch.float32, device='cuda', requires_grad=True) for a in (o,d)]
    rgb, opacity = render_sampled_rays(field, origin, direction, intervals, background)
    target = package['color'][:, xy[:,1], xy[:,0]].T
    delta = (rgb.detach()-target).abs()
    parity = dict(mean_abs_rgb=float(delta.mean()), p95_abs_rgb=float(delta.quantile(.95)),
                  mean_abs_alpha=float((opacity.detach()-(1-package['T'][0,xy[:,1],xy[:,0]])).abs().mean()))
    assert parity['mean_abs_rgb'] < .006, parity
    assert parity['p95_abs_rgb'] < .025, parity
    # One random six-dimensional direction checks the complete RGB pose chain rule.
    rotation = torch.tensor(pose[:3,:3], device='cuda').expand(len(xy),-1,-1)
    jac = []
    for channel in range(3):
        go,gd = torch.autograd.grad(rgb[:,channel].sum(), (origin,direction),retain_graph=channel<2)
        jac.append(pose_ray_jacobian(rotation,direction,go,gd))
    jac = torch.stack(jac,1).detach().cpu().numpy()
    tangent = np.array([.4,-.2,.3,.5,.2,-.4])
    predictions = []
    eps = 1e-4
    for sign in (-1,1):
        inc = np.eye(4)
        inc[:3,:3] = Rotation.from_rotvec(sign*eps*tangent[:3]).as_matrix()
        inc[:3,3] = sign*eps*tangent[3:]
        pp = inc@pose
        oo,dd = camera_rays(np.linalg.inv(pp)[None], xy[None], scene.intrinsics)
        ii = ray_intervals(field, oo,dd)
        with torch.no_grad():
            rr,_ = render_sampled_rays(field,*[torch.tensor(a,dtype=torch.float32,device='cuda') for a in (oo,dd)],ii,background)
        predictions.append(rr.cpu().numpy())
    numeric = (predictions[1]-predictions[0])/(2*eps)
    analytic = jac@tangent
    # Ignore crossing leaf/clamp boundaries, where the piecewise derivative is discontinuous.
    error = np.abs(analytic-numeric)
    jac_error = float(np.median(error))
    assert jac_error < .015, jac_error
    model.optimizer_init(cfg.optimizer)
    model.optimizer.zero_grad(set_to_none=True)
    loss = scene.add_lidar_loss(model, iteration, model._geo_grid_pts.sum()*0)
    loss.backward()
    grad = model._geo_grid_pts.grad
    active = grad.abs().flatten().topk(32).indices
    before = model._geo_grid_pts.detach().flatten()[active].clone()
    assert torch.isfinite(grad).all() and grad.abs().max() > 0
    model.optimizer.step()
    changed = (before-model._geo_grid_pts.detach().flatten()[active]).abs()
    assert changed.max() > 0
    report = dict(camera_caches='passed', upstream_hooks='passed', native_ray_parity=parity,
                  analytic_pose_gradient_median_error=jac_error, lidar_loss=float(loss.detach()),
                  lidar_density_gradient_max=float(grad.abs().max()), lidar_optimizer_update_max=float(changed.max()))
    (root/'integration_checks.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__ == '__main__':
    main()
