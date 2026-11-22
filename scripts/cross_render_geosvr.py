"""Render completed fields at identical camera queries, without further fitting.

Run in the GeoSVR environment with its native CUDA and src paths first.
This diagnoses field/query interactions; it does not supply ground-truth poses.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.config import cfg
from src.dataloader.data_pack import DataPack
from src.dataloader.pose_inputs import camera_table
from src.geosvr_ba import configure_geometry_camera, set_camera_pose
from src.geosvr_camera import raster_intrinsics
from src.shared_svraster_eval import bgr8, panel, render_scores, write_image, write_rows
from src.sparse_voxel_model import SparseVoxelModel
from scripts.compare_geosvr_schedule import validate_inputs


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',nargs=2,action='append',required=True,metavar=('LABEL','PATH'))
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--allow-camera-pixels-change',action='store_true')
    parser.add_argument('--allow-restored-prefix',action='store_true')
    args=parser.parse_args()
    if len(args.run)<2:parser.error('Provide at least two completed runs')
    labels={f'run_{i}':label for i,(label,_) in enumerate(args.run)}
    runs={f'run_{i}':Path(path).resolve() for i,(_,path) in enumerate(args.run)}
    records={key:json.loads((path/'run.json').read_text()) for key,path in runs.items()}
    if any(record['status']!='complete' or record['color_layout']!='voxel' for record in records.values()):
        parser.error('This native-CUDA cross-render diagnostic requires completed voxel-SH runs')
    validate_inputs(runs,records,
                    allow_camera_pixels_change=args.allow_camera_pixels_change,
                    allow_restored_prefix=args.allow_restored_prefix)
    metadata={key:json.loads((path/'input_manifest.json').read_text()) for key,path in runs.items()}
    poses={key:camera_table(path/'pose_final.txt',metadata[key]['frames']) for key,path in runs.items()}
    first=next(iter(runs));cfg.merge_from_file(str(runs[first]/'geosvr/config.yaml'))
    pack=DataPack(cfg.data,cfg.model.white_background)
    cameras=list(pack.get_test_cameras())
    frame_ids={Path(frame['image']).stem:i for i,frame in enumerate(metadata[first]['frames'])}
    selected=set(np.linspace(0,len(cameras)-1,4,dtype=int))
    previews={key:{} for key in runs};rows=[]
    out=args.output_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    for field,path in runs.items():
        cfg.merge_from_file(str(path/'geosvr/config.yaml'))
        model=SparseVoxelModel(cfg.model);model.load_iteration(records[field]['final_iteration'])
        for name in ('_geo_grid_pts','_sh0','_shs'):
            if not torch.isfinite(getattr(model,name)).all():
                raise FloatingPointError(f'Nonfinite {field}/{name}')
        for query,meta in metadata.items():
            native=raster_intrinsics(meta['intrinsics'],meta.get('geosvr_camera_pixels','legacy'))
            for i,camera in enumerate(cameras):
                frame=frame_ids[camera.image_name]
                camera.cx_p=native[0,2]/meta['image_size'][0]
                camera.cy_p=native[1,2]/meta['image_size'][1]
                camera.Cx,camera.Cy=camera.image_width/2,camera.image_height/2
                configure_geometry_camera(camera,meta)
                set_camera_pose(camera,poses[query][frame])
                package=model.render(camera,ss=1.)
                psnr,ssim=render_scores(package['color'],camera.image.cuda())
                rows.append(dict(field=field,query=query,frame=frame,psnr_db=psnr,ssim=ssim))
                if i in selected:
                    previews[query].setdefault(frame,[bgr8(camera.image)]).append(bgr8(package['color']))
        del model;torch.cuda.empty_cache()
        print('Completed field:',labels[field],flush=True)
    write_rows(out/'per_frame.csv',rows)
    for query,frames in previews.items():
        write_image(out/f'{query}_query.jpg',np.vstack([
            panel(frame,images,['Ground truth',*labels.values()]) for frame,images in frames.items()]))
    matrix={field:{query:{metric:float(np.mean([row[metric] for row in rows
        if row['field']==field and row['query']==query])) for metric in ('psnr_db','ssim')}
        for query in runs} for field in runs}
    diagonal_check={}
    for key,path in runs.items():
        expected=json.loads((path/'evaluation.json').read_text())['rendering']
        diagonal_check[key]={metric:matrix[key][key][metric]-expected[metric] for metric in ('psnr_db','ssim')}
        np.testing.assert_allclose(matrix[key][key]['psnr_db'],expected['psnr_db'],atol=1e-4,rtol=0)
        np.testing.assert_allclose(matrix[key][key]['ssim'],expected['ssim'],atol=1e-5,rtol=0)
    report=dict(runs={key:str(path) for key,path in runs.items()},labels=labels,
        matrix_field_then_query=matrix,camera_pixels={key:meta.get('geosvr_camera_pixels','legacy') for key,meta in metadata.items()},
        diagonal_minus_saved_evaluation=diagonal_check,
        restored_prefix_control=args.allow_restored_prefix,
        protocol='Each frozen field rendered with exactly the same heldout query pose and intrinsics within each column. No new pose fitting, image training or map adaptation. All native heldout pixels; per-frame PSNR then mean.',
        interpretation='Same-column differences isolate dependence on the trained field under that query. Fields and camera corrections co-adapt, so cross-query scores do not establish absolute field or pose accuracy.')
    (out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
