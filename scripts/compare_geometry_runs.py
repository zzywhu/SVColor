"""Compare matched GeoSVR ablations on common held-out camera and LiDAR samples."""
import argparse
import csv
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.spatial import cKDTree
import torch
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.corner_ray_pose import SH0RayField
from src.dataloader.data_pack import DataPack
from src.dataloader.lidar_rays import load_lidar_rays
from src.dataloader.pose_inputs import camera_table
from src.dataloader.reader_easycolor import associate, read_trajectory, read_xyz, timestamp_files
from src.lidar_pose_ba import ray_surfaces
from src.shared_svraster_ba import camera_with_pose
from src.shared_svraster_eval import bgr8, evaluate_lidar_reprojections, load_model, panel, render_scores, write_image


from src.lidar_evaluation import lidar_normals


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    args = parser.parse_args()
    records = json.loads(args.manifest.read_text())
    assert len(records) >= 2 and all(row['status'] == 'complete' for row in records)
    roots = {row['mode']: Path(row['output']) for row in records}
    reports = {name: json.loads((root / 'run.json').read_text()) for name, root in roots.items()}
    baseline = next(iter(reports.values()))
    meta = json.loads((Path(baseline['prepared']) / 'easycolor.json').read_text())
    poses, configs = {}, {}
    for name, root in roots.items():
        report = reports[name]
        assert report['status'] == 'complete'
        assert report['train_frames'] == baseline['train_frames']
        assert report['heldout_frames'] == baseline['heldout_frames']
        assert report['steps_per_arm'] == baseline['steps_per_arm']
        assert report['settings'] == baseline['settings']
        np.testing.assert_allclose(np.loadtxt(root / 'pose_init.txt'), np.loadtxt(next(iter(roots.values())) / 'pose_init.txt'),
                                   rtol=0, atol=0)
        config = yaml.safe_load((root / 'joint_ba/config.yaml').read_text())
        config.pop('geometric', None)
        config['data'].pop('source_path')
        configs[name] = config
        assert config == next(iter(configs.values()))
        poses[name] = camera_table(root / 'pose_final.txt', meta['frames'])
    out = list(roots.values())[-1] / 'comparison/geosvr'
    out.mkdir(exist_ok=True)
    train, test = np.array(baseline['train_frames']), np.array(baseline['heldout_frames'])
    reprojection = evaluate_lidar_reprojections(out, meta, train, test, poses)
    rays = load_lidar_rays(meta, 512, split='test', max_scans=32, seed=1289)
    measured_normals, normal_support = lidar_normals(meta, rays)
    depth_arrays, normal_arrays, supports = {}, {}, {}
    rgb_previews, normal_previews, depth_previews = {}, {}, {}
    cross_rendering = {}
    pack = DataPack(baseline['prepared'], use_test=True, test_every=test[1]-test[0])
    cameras = pack.get_test_cameras()
    selected = np.linspace(0, len(test) - 1, 4, dtype=int)
    for name, root in roots.items():
        model = load_model(root / 'joint_ba', baseline['steps_per_arm'])
        field = SH0RayField(model, near=.02, far=40.)
        depths, normals, support = ray_surfaces(field, rays.origins, rays.directions)
        depth_arrays[name], normal_arrays[name], supports[name] = depths, normals, support
        rgb_previews[name], normal_previews[name], depth_previews[name] = [], [], []
        for index in selected:
            camera = camera_with_pose(cameras[index], poses[name][test[index]])
            pkg = model.render(camera, ss=1., output_depth=True, output_normal=True, output_T=True)
            depth, alpha = pkg['depth'][2], 1 - pkg['T'][0]
            valid = (depth > 0) & (alpha > .5)
            normal = F.normalize(pkg['normal'], dim=0)
            normal = torch.where(valid, .5 * normal + .5, 0.)
            d8 = ((depth.clamp(1, 80).log() / np.log(80)) * 255).byte().cpu().numpy()
            colored = cv2.applyColorMap(d8, cv2.COLORMAP_TURBO)
            colored[~valid.cpu().numpy()] = 0
            rgb_previews[name].append(bgr8(pkg['color']))
            normal_previews[name].append(bgr8(normal))
            depth_previews[name].append(colored)
        cross_rendering[name] = {}
        for query_name, query_poses in poses.items():
            values = []
            for frame, camera in zip(test, cameras):
                rgb = model.render(camera_with_pose(camera, query_poses[frame]))['color']
                values.append(render_scores(rgb, camera.image.cuda()))
            means = np.mean(values, axis=0)
            cross_rendering[name][query_name] = dict(psnr_db=float(means[0]), ssim=float(means[1]))
        del model, field
        torch.cuda.empty_cache()
    common = np.logical_and.reduce(list(supports.values()))
    common_normal = common & normal_support
    geometry = dict(rays=len(rays.ranges), scans=len(rays.scan_names), common_rays=int(common.sum()),
                    common_normals=int(common_normal.sum()), methods={})
    names = list(roots)
    for name in names:
        errors = np.abs(depth_arrays[name] - rays.ranges)
        angles = np.rad2deg(np.arccos(np.abs((normal_arrays[name] * measured_normals).sum(1)).clip(0, 1)))
        geometry['methods'][name] = dict(
            coverage=float(supports[name].mean()),
            common_median_range_error_m=float(np.median(errors[common])),
            common_mean_range_error_m=float(np.mean(errors[common])),
            common_within_15cm=float((errors[common] <= .15).mean()),
            common_median_normal_error_deg=float(np.median(angles[common_normal])),
            voxels=int(torch.load(roots[name] / 'joint_ba/checkpoints' /
                        f"iter{baseline['steps_per_arm']:06d}_model.pt", map_location='cpu',
                        mmap=True, weights_only=True)['octpath'].shape[0]),
        )
    for filename, previews in [('rgb.jpg', rgb_previews), ('normal.jpg', normal_previews), ('depth.jpg', depth_previews)]:
        rows = [panel(int(test[index]), [bgr8(cameras[index].image)] + [previews[name][j] for name in names],
                      ['Ground truth'] + names) for j, index in enumerate(selected)]
        write_image(out / filename, np.vstack(rows))
    summary = dict(runs={name: str(root) for name, root in roots.items()}, geometry=geometry,
                   reprojection=reprojection,
                   depth_visualization=dict(units='camera-Z metres', scale='log', minimum_m=1, maximum_m=80),
                   normal_visualization='World-space unit normals, RGB = (normal + 1) / 2',
                   rendering={name: reports[name]['rendering']['candidate'] for name in names},
                   rendering_cross_query=cross_rendering,
                   seconds={name: reports[name]['seconds_in_this_invocation'] for name in names},
                   caveat='Held-out RGB localizes its own query poses. LiDAR normals use planar PCA neighborhoods.')
    rows = list(csv.DictReader((out / 'reprojection_per_frame.csv').open()))
    summary['paired_reprojection'] = {}
    for name in names[1:]:
        gains = np.array([float(row[f'{name}_psnr_common_db']) - float(row[f'{names[0]}_psnr_common_db'])
                          for row in rows])
        summary['paired_reprojection'][name] = dict(improved_frames=int((gains > 0).sum()), frames=len(gains),
                                                   median_gain_db=float(np.median(gains)),
                                                   mean_gain_db=float(gains.mean()))
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
