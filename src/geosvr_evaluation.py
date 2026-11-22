"""Native GeoSVR rendering, held-out LiDAR geometry and EasyColor pose scoring."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from src.config import cfg
from src.dataloader.data_pack import DataPack
from src.dataloader.pose_inputs import camera_table
from src.dataloader.lidar_rays import load_lidar_rays
from src.geosvr_ba import set_camera_pose
from src.geosvr_camera import configure_geometry_camera
from src.corner_ray_pose import SH0RayField
from src.lidar_pose_ba import ray_surfaces
from src.shared_svraster_eval import bgr8, render_scores, panel, write_image, write_rows, evaluate_lidar_reprojections
from src.sparse_voxel_model import SparseVoxelModel
from src.lidar_evaluation import lidar_normals


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    root = args.run.resolve()
    record = json.loads((root/'run.json').read_text())
    meta = json.loads((root/'input_manifest.json').read_text())
    cfg.merge_from_file(str(root/'geosvr/config.yaml'))
    pack = DataPack(cfg.data, cfg.model.white_background)
    final = camera_table(root/'pose_final.txt', meta['frames'])
    initial = camera_table(root/'pose_init.txt', meta['frames'])
    indices = {Path(frame['image']).stem:i for i,frame in enumerate(meta['frames'])}
    cameras = list(pack.get_train_cameras())+list(pack.get_test_cameras())
    for camera in cameras:
        configure_geometry_camera(camera, meta)
        set_camera_pose(camera, final[indices[camera.image_name]])
    model_type = SparseVoxelModel
    if record.get('color_layout') == 'corner':
        from src.geosvr_corner import CornerSparseVoxelModel
        model_type = CornerSparseVoxelModel
    elif record.get('color_layout') == 'corner_sh0':
        from src.geosvr_mixed import MixedSparseVoxelModel
        model_type = MixedSparseVoxelModel
    model = model_type(cfg.model)
    model.load_iteration(record['final_iteration'])
    for name in ('_geo_grid_pts','_sh0','_shs'):
        if not torch.isfinite(getattr(model,name)).all():
            raise FloatingPointError(f'Cannot evaluate invalid checkpoint: nonfinite {name}')
    model.n_samp_per_vox = dict(triinterp1=1, triinterp3=3, triinterp=2)[model.vox_geo_mode]
    out = root/'comparison'
    out.mkdir(exist_ok=True)
    render_dir = out/'heldout'
    render_dir.mkdir(exist_ok=True)
    selected = np.linspace(0, len(pack.get_test_cameras())-1, 4, dtype=int)
    rows, previews = [], []
    for i,camera in enumerate(pack.get_test_cameras()):
        frame = indices[camera.image_name]
        package = model.render(camera, ss=1., output_depth=True, output_normal=True, output_T=True)
        psnr, ssim = render_scores(package['color'], camera.image.cuda())
        rows.append(dict(frame=frame, psnr_db=psnr, ssim=ssim))
        write_image(render_dir/f'{frame:06d}.png', bgr8(package['color']))
        if i in selected:
            depth = package['depth'][2]
            valid = (package['T'][0] < .5) & (depth > 0) & (depth < 30)
            d8 = (depth.clamp(.5,30).div(.5).log()/np.log(60)*255).byte().cpu().numpy()
            color_depth = cv2.applyColorMap(d8,cv2.COLORMAP_TURBO)
            color_depth[~valid.cpu().numpy()] = 0
            normal = torch.nn.functional.normalize(package['normal'],dim=0)
            normal = torch.where(valid, normal*.5+.5, 0.)
            previews.append(panel(frame,[bgr8(camera.image),bgr8(package['color']),color_depth,bgr8(normal)],
                ['Ground truth','GeoSVR RGB','Median depth','Rendered normal']))
    write_rows(out/'render_per_frame.csv',rows)
    write_image(out/'render.jpg',np.vstack(previews))
    measured = load_lidar_rays(meta,512,split='test',max_scans=32,seed=1289)
    truth_normals,truth_support = lidar_normals(meta,measured)
    field = SH0RayField(model,near=.02,far=40.)
    depth,normal,support = ray_surfaces(field,measured.origins,measured.directions)
    error = np.abs(depth-measured.ranges)
    angle = np.rad2deg(np.arccos(np.abs((normal*truth_normals).sum(1)).clip(0,1)))
    valid_normal = support & truth_support
    np.savez_compressed(out/'lidar_arrays.npz',depth=depth,normal=normal,support=support,
        ranges=measured.ranges,truth_normals=truth_normals,truth_support=truth_support)
    report = dict(rendering=dict(psnr_db=float(np.mean([r['psnr_db'] for r in rows])),
                                 ssim=float(np.mean([r['ssim'] for r in rows]))),
        heldout_lidar_consistency=dict(scans=len(measured.scan_names),rays=len(measured.ranges),
            coverage=float(support.mean()),median_range_error_m=float(np.median(error[support])),
            median_normal_error_deg=float(np.median(angle[valid_normal]))),
        voxels=model.num_voxels,query_poses='Each method own final poses; heldout RGB only localizes its own pose',
        localization_protocol=record.get('localization_protocol',dict(rounds=4,lm_steps_per_round=4,sampling='resample',field_frozen=True)),
        heldout_rgb_used_in_field_training_or_surface_coloring=False,
        lidar_consistency_protocol='Agreement with heldout raw LiDAR returns and locally estimated LiDAR normals under the same estimated trajectory. Not independent ground-truth surface or mesh accuracy.')
    del field,model
    torch.cuda.empty_cache()
    if record['pose_optimization']:
        report['pose_reprojection'] = evaluate_lidar_reprojections(out,meta,np.asarray(record['train_frames']),
            np.asarray(record['heldout_frames']),dict(easycolor_initial=initial,candidate=final))
    else:
        report['pose_reprojection'] = 'Fixed poses: raw-LiDAR coloring/reprojection is unchanged by scene training'
    (root/'evaluation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__ == '__main__':
    main()
