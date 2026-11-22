"""Matched camera-only parameterization control on one immutable GeoSVR field.

Native worker entry. LiDAR geometry/rays, density and SH are fixed. Both arms
start at raw camera poses, execute the same BA blocks and heldout localization,
and are scored by independent train-photo-colored LiDAR reprojection.
"""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter
from zoneinfo import ZoneInfo

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from src.config import cfg
from src.dataloader.data_pack import DataPack
from src.dataloader.pose_inputs import camera_table
from src.geosvr_ba import GeoSVColor, set_camera_pose
from src.sparse_voxel_model import SparseVoxelModel

ROOT=Path(__file__).resolve().parents[1]


def save(path,record):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(record,indent=2)+'\n');temp.replace(path)


def pose_audit(run,meta,train):
    initial=camera_table(run/'pose_init.txt',meta['frames']);final=camera_table(run/'pose_final.txt',meta['frames'])
    shift=np.linalg.norm(np.linalg.inv(final)[:,:3,3]-np.linalg.inv(initial)[:,:3,3],axis=1)
    angle=np.rad2deg(Rotation.from_matrix(final[:,:3,:3]@initial[:,:3,:3].transpose(0,2,1)).magnitude())
    return dict(median_train_change_m=float(np.median(shift[train])),max_train_change_m=float(shift[train].max()),
        train_gt_05m=int((shift[train]>.5).sum()),largest=[dict(frame=int(i),translation_m=float(shift[i]),rotation_deg=float(angle[i]))
        for i in np.argsort(shift)[-10:][::-1]])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference_run',type=Path)
    parser.add_argument('--blocks',type=int,default=53)
    args=parser.parse_args()
    reference=args.reference_run.resolve();base=json.loads((reference/'run.json').read_text())
    if base['status']!='complete' or base['color_layout']!='voxel':parser.error('Expected a completed voxel-SH field')
    meta=json.loads((reference/'input_manifest.json').read_text());parent=reference.parent
    stamp=datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')
    report_path=parent/f'pose_parameterization_control_{stamp}.json'
    report=dict(status='starting',source_field=str(reference),scope='Frozen-field camera optimization only',
        density_updates=0,color_updates=0,physical_lidar_trajectory='fixed',body_variables='Camera-only auxiliary copies',
        additional_body_priors=False,gauge='Fix first training auxiliary pose;6N camera-equivalent degrees of freedom',arms={})
    save(report_path,report);print('REPORT',report_path,flush=True)
    cfg.merge_from_file(str(reference/'geosvr/config.yaml'))
    pack=DataPack(cfg.data,cfg.model.white_background)
    index={Path(frame['image']).stem:i for i,frame in enumerate(meta['frames'])}
    all_cameras=list(pack.get_train_cameras())+list(pack.get_test_cameras())
    initial=np.asarray([frame['w2c'] for frame in meta['frames']])
    model=SparseVoxelModel(cfg.model);model.load_iteration(base['final_iteration'])
    versions={name:getattr(model,name)._version for name in ('_geo_grid_pts','_sh0','_shs')}
    blocks=list(range(base['settings']['pose_start'],base['final_iteration']-base['settings']['pose_stop_margin']+1,base['settings']['pose_every']))[:args.blocks]
    if not blocks:parser.error('No pose blocks selected')
    report['pose_blocks']=blocks;report['lm_steps_per_block']=3;save(report_path,report)
    started=perf_counter()
    try:
        for mode in ('camera','extrinsic-body'):
            report['status']='pose_optimizing'
            out=parent/datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')
            out.mkdir(exist_ok=False)
            settings=dict(base['settings'],pose_parameterization=mode)
            for name in ('input_manifest.json','pose_init.txt'):(out/name).write_bytes((reference/name).read_bytes())
            (out/'input').symlink_to(reference/'input',target_is_directory=True)
            (out/'geosvr').symlink_to(reference/'geosvr',target_is_directory=True)
            hook=dict(metadata=meta,output=str(out),steps=base['final_iteration'],settings=settings)
            (out/'hooks.json').write_text(json.dumps(hook,indent=2)+'\n')
            record=dict(base,status='pose_optimizing',experiment_scope='frozen_field_pose_only',source_field=str(reference),
                prepared=str(out/'input'),settings=settings,training_updates=0,optimizer='No map optimizer; camera-only analytic LM',
                source_command=base['command'],restored_training_state=False,prefix_run=None,entry_profile='pose_parameterization_control')
            save(out/'run.json',record)
            report['arms'][mode]=dict(output=str(out),status='pose_optimizing');save(report_path,report)
            for camera in all_cameras:set_camera_pose(camera,initial[index[camera.image_name]])
            scene=GeoSVColor(hook);scene.initialize(pack);scene.bind_model(model)
            rays_before=tuple(value.clone() for value in (scene.origins,scene.directions,scene.ranges))
            arm_start=perf_counter()
            for iteration in blocks:
                scene.update_poses(model,pack,iteration)
                report['arms'][mode]['last_pose_block']=iteration;save(report_path,report)
            scene.finalize(model,pack)
            unchanged=all(torch.equal(before,after) for before,after in zip(rays_before,(scene.origins,scene.directions,scene.ranges)))
            if not unchanged:raise RuntimeError('Auxiliary poses changed physical LiDAR rays')
            record.update(status='trained',pose_optimization_seconds=perf_counter()-arm_start,physical_lidar_rays_unchanged=unchanged)
            save(out/'run.json',record)
            report['arms'][mode].update(status='localized',pose_audit=pose_audit(out,meta,np.asarray(base['train_frames'])))
            save(report_path,report)
            del scene,rays_before;torch.cuda.empty_cache()
        report['field_versions_unchanged']=all(getattr(model,name)._version==version for name,version in versions.items())
        if not report['field_versions_unchanged']:raise RuntimeError('Control changed scene parameters')
        del model;torch.cuda.empty_cache()
        for mode,arm in report['arms'].items():
            out=Path(arm['output']);record=json.loads((out/'run.json').read_text())
            report['status']='evaluating';arm['status']='evaluating';save(report_path,report)
            with (out/'evaluation.log').open('w') as log:
                subprocess.run([base['command'][0],str(ROOT/'scripts/evaluate_geosvr_ba.py'),str(out)],
                    cwd=base['checkout'],env=os.environ.copy(),stdout=log,stderr=subprocess.STDOUT,check=True)
            record.update(status='complete',evaluation=json.loads((out/'evaluation.json').read_text()),seconds=record['pose_optimization_seconds'])
            save(out/'run.json',record);arm['status']='complete';save(report_path,report)
        first=Path(report['arms']['camera']['output']);second=Path(report['arms']['extrinsic-body']['output'])
        with (second/'parameterization_comparison.log').open('w') as log:
            subprocess.run([base['command'][0],str(ROOT/'scripts/compare_geosvr_schedule.py'),
                '--reference-run',str(first),'--candidate-run',str(second),
                '--reference-label','Direct camera poses','--candidate-label','Shared extrinsic + auxiliary poses',
                '--allow-pose-parameterization-change','--output-dir',str(second/'pose_parameterization_comparison')],
                cwd=ROOT,env=os.environ.copy(),stdout=log,stderr=subprocess.STDOUT,check=True)
        report.update(status='complete',comparison=str(second/'pose_parameterization_comparison/summary.json'))
    except BaseException as error:
        report.update(status='failed',error=str(error));raise
    finally:
        report['seconds']=perf_counter()-started;save(report_path,report)


if __name__=='__main__':main()
