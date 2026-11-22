"""Compare voxel/corner SH BA using native images and common EasyColor reprojection masks."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from src.dataloader.pose_inputs import camera_table
from src.shared_svraster_eval import evaluate_lidar_reprojections


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--voxel-run',type=Path,required=True)
    parser.add_argument('--corner-run',type=Path,required=True)
    parser.add_argument('--mixed-run',type=Path)
    args = parser.parse_args()
    runs = dict(voxel_sh=args.voxel_run.resolve(),corner_sh=args.corner_run.resolve())
    if args.mixed_run:
        runs['mixed_sh'] = args.mixed_run.resolve()
    records = {name:json.loads((run/'run.json').read_text()) for name,run in runs.items()}
    a = records['voxel_sh']
    for b in list(records.values())[1:]:
        for key in ('pose_sha256','train_frames','heldout_frames','training_updates','settings'):
            if a[key] != b[key]:
                raise ValueError(f'Unmatched SH comparison: {key}')
    target = list(runs.values())[-1]
    meta = json.loads((target/'input_manifest.json').read_text())
    out = target/'sh_comparison'
    out.mkdir(exist_ok=True)
    poses = {'easycolor_initial':camera_table(runs['voxel_sh']/'pose_init.txt',meta['frames'])}
    poses.update({name:camera_table(run/'pose_final.txt',meta['frames']) for name,run in runs.items()})
    reprojection = evaluate_lidar_reprojections(out,meta,np.asarray(a['train_frames']),np.asarray(a['heldout_frames']),poses)
    arrays = {name:np.load(run/'comparison/lidar_arrays.npz') for name,run in runs.items()}
    for x in arrays.values():
        np.testing.assert_array_equal(arrays['voxel_sh']['ranges'],x['ranges'])
    common = np.logical_and.reduce([x['support'] for x in arrays.values()])
    common_normal = common & np.logical_and.reduce([x['truth_support'] for x in arrays.values()])
    geometry = {}
    for name,x in arrays.items():
        error = np.abs(x['depth']-x['ranges'])
        angle = np.degrees(np.arccos(np.abs((x['normal']*x['truth_normals']).sum(1)).clip(0,1)))
        geometry[name] = dict(common_rays=int(common.sum()),median_range_error_m=float(np.median(error[common])),
            common_normal_rays=int(common_normal.sum()),median_normal_error_deg=float(np.median(angle[common_normal])))
    previews = [cv2.imread(str(run/'comparison/render.jpg')) for run in runs.values()]
    if any(im is None for im in previews) or any(im.shape!=previews[0].shape for im in previews):
        raise ValueError('Expected matched heldout preview layouts')
    height,width = previews[0].shape[:2]
    cell_w,cell_h = width//4,height//4
    for label,column in (('RGB',1),('Depth',2),('Normal',3)):
        rows = []
        for row in range(4):
            region = slice(row*cell_h,(row+1)*cell_h)
            cells = [previews[0][region,:cell_w].copy()]
            for name,im in zip(('Voxel SH','Corner SH','Corner SH0'),previews):
                cell = im[region,column*cell_w:(column+1)*cell_w].copy()
                cell[:31] = 24
                cv2.putText(cell,f'{name} | {label}',(8,21),cv2.FONT_HERSHEY_SIMPLEX,.53,(243,243,243),1,cv2.LINE_AA)
                cells.append(cell)
            rows.append(np.hstack(cells))
        if not cv2.imwrite(str(out/f'{label.lower()}.jpg'),np.vstack(rows)):
            raise OSError('Cannot save SH comparison')
    report = dict(status='complete',runs={name:str(run) for name,run in runs.items()},
        reprojection=reprojection,heldout_lidar_consistency_common=geometry,
        lidar_consistency_protocol='Agreement with heldout raw LiDAR returns and estimated LiDAR normals under the same estimated trajectory; not absolute surface or mesh accuracy.',
        rendering={name:json.loads((run/'evaluation.json').read_text())['rendering'] for name,run in runs.items()})
    (out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__ == '__main__':
    main()
