"""Matched schedule comparison with independent coloring and common near/far masks."""
import argparse
import csv
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import cv2
import numpy as np
import yaml
from src.dataloader.lidar_rays import load_lidar_rays
from src.dataloader.pose_inputs import camera_table
from src.geosvr_camera import pose_intrinsics
from src.geosvr_recovery import training_lineage
from src.shared_svraster_eval import evaluate_lidar_reprojections,read_image,panel,write_image,write_rows


def reference_masks(points,pose,k,width,height):
    """Independent raw-LiDAR z-buffer, 3x3 splats, metric camera range bins."""
    q=points@pose[:3,:3].T+pose[:3,3]
    keep=q[:,2]>.1;q=q[keep]
    uv=np.floor(q[:,:2]/q[:,2:]*np.diag(k)[:2]+k[:2,2]+.5).astype(int)
    z=np.full(width*height,np.inf,np.float32)
    for dx in (-1,0,1):
        for dy in (-1,0,1):
            u,v=(uv+[dx,dy]).T;inside=(u>=0)&(u<width)&(v>=0)&(v<height)
            np.minimum.at(z,v[inside]*width+u[inside],q[inside,2])
    z=z.reshape(height,width)
    y,x=np.mgrid[:height,:width]
    distance=z*np.sqrt(1+((x-k[0,2])/k[0,0])**2+((y-k[1,2])/k[1,1])**2)
    near=np.isfinite(distance)&(distance<20)
    far=np.isfinite(distance)&(distance>30)&(distance<100)
    near[:5]=near[-5:]=False;near[:,:5]=near[:,-5:]=False
    far[:5]=far[-5:]=False;far[:,:5]=far[:,-5:]=False
    return near,far


def ssim_map(a,b):
    a,b=a.astype(np.float64)/255,b.astype(np.float64)/255
    blur=lambda x:cv2.GaussianBlur(x,(11,11),1.5)
    ma,mb=blur(a),blur(b)
    va,vb=blur(a*a)-ma*ma,blur(b*b)-mb*mb
    cov=blur(a*b)-ma*mb
    return (((2*ma*mb+.01**2)*(2*cov+.03**2))/
            ((ma*ma+mb*mb+.01**2)*(va+vb+.03**2))).mean(2)


def runtime_summary(run,record):
    pose_file=run/'pose_updates.jsonl'
    updates=[json.loads(line) for line in pose_file.read_text().splitlines()] if pose_file.exists() else []
    events_file=run/'schedule_events.jsonl'
    events=[json.loads(line) for line in events_file.read_text().splitlines()] if events_file.exists() else []
    audit=next((event for event in reversed(events) if event['event']=='final_audit'),None)
    lineage=training_lineage(run,record) if record.get('restored_training_state') else None
    effective_updates,effective_ba_seconds=[],[]
    for item in lineage or []:
        path=Path(item['run'])/'pose_updates.jsonl'
        if path.exists():
            for line in path.read_text().splitlines():
                update=json.loads(line)
                if item['start_iteration']<update['step']<=item['used_until']:
                    effective_updates.append(update);effective_ba_seconds.append(update['seconds'])
    return dict(training_updates=record['training_updates'],wall_seconds=record['seconds'],
        native_iterations=record['training_updates'],scene_optimizer_steps=2*record['training_updates'],
        prefix_iterations=record['start_iteration'],effective_native_iterations=record['final_iteration'],
        restored_lineage=lineage,effective_ba_calls=len(effective_updates) if lineage else len(updates),
        effective_ba_seconds=float(sum(effective_ba_seconds)) if lineage else float(sum(item['seconds'] for item in updates)),
        wall_scope=('Frozen-field camera BA and heldout localization only; no map updates'
                    if record.get('experiment_scope')=='frozen_field_pose_only' else
                    'Preparation after export, training, heldout localization and per-run evaluation; excludes this comparison'),
        ba_calls=len(updates),ba_seconds=float(sum(item['seconds'] for item in updates)),
        ba_last_step=updates[-1]['step'] if updates else None,
        actual_structure_steps=[event['step'] for event in events if event['event']=='adaptation'],
        final_schedule_audit=audit)


def geometry_summary(values,common,normal_common):
    error=np.abs(values['depth']-values['ranges'])
    angle=np.rad2deg(np.arccos(np.abs((values['normal']*values['truth_normals']).sum(1)).clip(0,1)))
    return dict(common_rays=int(common.sum()),
        median_range_error_m=float(np.median(error[common])) if common.any() else None,
        p90_range_error_m=float(np.quantile(error[common],.9)) if common.any() else None,
        common_normal_rays=int(normal_common.sum()),
        median_normal_error_deg=float(np.median(angle[normal_common])) if normal_common.any() else None,
        own_coverage=float(values['support'].mean()),
        all_rays_within5cm=float((values['support']&(error<.05)).mean()),
        all_rays_within10cm=float((values['support']&(error<.1)).mean()),
        all_rays_within50cm=float((values['support']&(error<.5)).mean()))


def paired_reprojection_summary(path):
    rows=list(csv.DictReader(path.open()))
    keys=('legacy_schedule_psnr_common_db','coupled_schedule_psnr_common_db')
    pairs=[(int(row['frame']),float(row[keys[1]])-float(row[keys[0]]))
           for row in rows if all(row[key] for key in keys)]
    if not pairs:return dict(frames=0)
    delta=np.asarray([value for _,value in pairs])
    return dict(frames=len(pairs),mean_db=float(delta.mean()),median_db=float(np.median(delta)),
        fraction_improved=float((delta>0).mean()),p10_db=float(np.quantile(delta,.1)),
        worst_frames=[dict(frame=frame,delta_db=value) for frame,value in sorted(pairs,key=lambda item:item[1])[:6]])


def validate_inputs(runs,records,allow_color_layout_change=False,allow_camera_pixels_change=False,
                    allow_lidar_weight_change=False,allow_restored_prefix=False,
                    allow_pose_parameterization_change=False,allow_pose_safeguard_change=False,
                    allow_pose_backend_change=False,allow_pose_photo_change=False,allow_camera_confidence_change=False,
                    allow_pose_update_policy_change=False,allow_ba_sampling_change=False,allow_ba_sh_weight_change=False):
    first=next(iter(records.values()))
    manifests=[json.loads((run/'input_manifest.json').read_text()) for run in runs.values()]
    configs=[yaml.safe_load((run/'geosvr/config.yaml').read_text()) for run in runs.values()]
    for record,manifest in zip(records.values(),manifests):
        if record.get('camera_pixels','legacy')!=manifest.get('geosvr_camera_pixels','legacy'):
            raise ValueError('Camera pixel convention disagrees with its exported manifest')
        pose_intrinsics(manifest)  # Validate the declared raw/raster conversion.
    if allow_restored_prefix:
        for run,record in zip(runs.values(),records.values()):
            lineage=training_lineage(run,record)
            if sum(item['used_updates'] for item in lineage)!=record['final_iteration']:
                raise ValueError('Continuation does not cover the full declared training budget')
    for index,record in enumerate(list(records.values())[1:],1):
        if (not allow_ba_sh_weight_change and
            first['settings'].get('sh_weight',.25)!=record['settings'].get('sh_weight',.25)):
            raise ValueError('BA SH factor weight differs; explicitly declare the BA SH control')
        if (not allow_ba_sampling_change and
            first['settings'].get('ba_sampling','baseline')!=record['settings'].get('ba_sampling','baseline')):
            raise ValueError('BA sampling differs; explicitly declare the LiDAR-supported sampling control')
        if (not allow_pose_update_policy_change and
            first['settings'].get('pose_update_policy','baseline')!=record['settings'].get('pose_update_policy','baseline')):
            raise ValueError('Camera update policy differs; explicitly declare the look-ahead RGB control')
        if (not allow_camera_confidence_change and
            first['settings'].get('camera_confidence','off')!=record['settings'].get('camera_confidence','off')):
            raise ValueError('Camera-confidence map sampling differs; explicitly declare the confidence control')
        if (not allow_pose_photo_change and
            first['settings'].get('pose_photo','gray')!=record['settings'].get('pose_photo','gray')):
            raise ValueError('Pose photometric metric differs; explicitly declare the planar NCC control')
        if (not allow_pose_backend_change and
            first['settings'].get('pose_backend','pairwise')!=record['settings'].get('pose_backend','pairwise')):
            raise ValueError('Pose backend differs; explicitly declare the shared-surface BA control')
        if (not allow_pose_safeguard_change and
            first['settings'].get('pose_safeguard','off')!=record['settings'].get('pose_safeguard','off')):
            raise ValueError('Pose safeguard differs; explicitly declare the safeguard control')
        if (not allow_pose_parameterization_change and
            first['settings'].get('pose_parameterization','camera')!=record['settings'].get('pose_parameterization','camera')):
            raise ValueError('Pose parameterization differs; explicitly declare the parameterization control')
        budget='final_iteration' if allow_restored_prefix else 'training_updates'
        for key in ('pose_sha256','train_frames','heldout_frames',budget):
            if first[key]!=record[key]:raise ValueError(f'Unmatched study field: {key}')
        if not allow_color_layout_change and first['color_layout']!=record['color_layout']:
            raise ValueError('Color layout differs; explicitly declare the representation control')
        if not allow_camera_pixels_change and first.get('camera_pixels','legacy')!=record.get('camera_pixels','legacy'):
            raise ValueError('Camera pixel convention differs; explicitly declare the camera model control')
        for key in ('lidar_weight','pose_enabled'):
            if key=='lidar_weight' and allow_lidar_weight_change:continue
            if first['settings'][key]!=record['settings'][key]:raise ValueError(f'Unmatched factor: {key}')
        for key in ('trajectory_sha256','calibration_sha256','image_size','intrinsics','preparation'):
            if manifests[0][key]!=manifests[index][key]:raise ValueError(f'Unmatched capture: {key}')
        for key in ('regularizer','bounding','auto_exposure'):
            if configs[0].get(key)!=configs[index].get(key):raise ValueError(f'Unmatched native factor: {key}')
        for section,exempt in (
            ('data',{'source_path'}),
            ('optimizer',{'lr_decay_ckpt','lr_decay_mult'}),
            ('procedure',{'prune_from','prune_until','prune_every','subdivide_from','subdivide_until','subdivide_every'}),
        ):
            factors=[{key:value for key,value in configs[j][section].items() if key not in exempt} for j in (0,index)]
            if factors[0]!=factors[1]:raise ValueError(f'Unmatched native {section} settings beyond declared scheduling fields')
        initializers=[dict(configs[j]['init']) for j in (0,index)]
        if first['settings'].get('sh_warmup',0)!=record['settings'].get('sh_warmup',0):
            for initializer in initializers:initializer.pop('sh_degree_init')
        if initializers[0]!=initializers[1]:raise ValueError('Unmatched native initialization')
        models=[{key:value for key,value in configs[j]['model'].items() if key!='model_path'} for j in (0,index)]
        if models[0]!=models[1]:raise ValueError('Unmatched native rendering model')
    return manifests[1]


def evaluation_view(run,rounds=None,sampling='resample'):
    if rounds is None:
        return dict(pose=run/'pose_final.txt',images=run/'comparison/heldout',
            metrics=json.loads((run/'evaluation.json').read_text())['rendering'])
    directory=run/('heldout_convergence' if sampling=='resample' else 'heldout_fixed_samples')
    report=json.loads((directory/'summary.json').read_text());name=f'round_{rounds:02d}'
    if (Path(report['source_run']).resolve()!=run.resolve() or rounds not in report['budgets'] or
        report.get('sampling','resample')!=sampling or
        not report.get('train_poses_unchanged') or not report.get('frozen_scene_version_counters_unchanged') or
        not report.get('full_native_pngs')):
        raise ValueError(f'Incomplete or mismatched localization protocol: {directory}')
    return dict(pose=directory/f'pose_{name}.txt',images=directory/name/'heldout',
        metrics={key:report['rendering'][name][key] for key in ('psnr_db','ssim')})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-run',type=Path,required=True)
    parser.add_argument('--candidate-run',type=Path,required=True)
    parser.add_argument('--reference-label',default='Legacy schedule')
    parser.add_argument('--candidate-label',default='Coupled schedule')
    parser.add_argument('--additional-run',nargs=2,action='append',default=[],metavar=('LABEL','PATH'))
    parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--allow-color-layout-change',action='store_true')
    parser.add_argument('--allow-camera-pixels-change',action='store_true')
    parser.add_argument('--allow-lidar-weight-change',action='store_true')
    parser.add_argument('--allow-pose-parameterization-change',action='store_true')
    parser.add_argument('--allow-pose-safeguard-change',action='store_true')
    parser.add_argument('--allow-pose-backend-change',action='store_true')
    parser.add_argument('--allow-pose-photo-change',action='store_true')
    parser.add_argument('--allow-camera-confidence-change',action='store_true')
    parser.add_argument('--allow-pose-update-policy-change',action='store_true')
    parser.add_argument('--allow-ba-sampling-change',action='store_true')
    parser.add_argument('--allow-ba-sh-weight-change',action='store_true')
    parser.add_argument('--allow-restored-prefix',action='store_true',help='Compare full effective budgets, verifying exact checkpoint ancestry')
    parser.add_argument('--localization-rounds',type=int,help='Use this same frozen-field localization budget for every arm; original scores are preserved')
    parser.add_argument('--candidate-localization-sampling',choices=('resample','fixed'),
                        help='Explicit localization-only ablation; requires identical reference/candidate field and a round budget')
    args=parser.parse_args()
    if args.candidate_localization_sampling and (args.localization_rounds is None or args.additional_run or
        args.reference_run.resolve()!=args.candidate_run.resolve()):
        parser.error('Sampling-policy control requires the same field, an explicit shared round budget and no additional methods')
    runs=dict(legacy_schedule=args.reference_run.resolve(),coupled_schedule=args.candidate_run.resolve())
    labels=dict(zip(runs,(args.reference_label,args.candidate_label)))
    for index,(label,path) in enumerate(args.additional_run):
        name=f'additional_{index}';runs[name]=Path(path).resolve();labels[name]=label
    records={name:json.loads((run/'run.json').read_text()) for name,run in runs.items()}
    a=next(iter(records.values()));meta=validate_inputs(runs,records,args.allow_color_layout_change,
        args.allow_camera_pixels_change,args.allow_lidar_weight_change,args.allow_restored_prefix,
        args.allow_pose_parameterization_change,args.allow_pose_safeguard_change,args.allow_pose_backend_change,args.allow_pose_photo_change,args.allow_camera_confidence_change,args.allow_pose_update_policy_change,args.allow_ba_sampling_change,args.allow_ba_sh_weight_change)
    native_rounds={record['settings'].get('heldout_rounds',4) for record in records.values()}
    if args.localization_rounds is None and len(native_rounds)!=1:
        raise ValueError('Unmatched heldout localization budgets')
    suffix=f'schedule_comparison_round{args.localization_rounds}' if args.localization_rounds is not None else 'schedule_comparison'
    if args.candidate_localization_sampling:suffix=f'sampling_comparison_round{args.localization_rounds}'
    out=(args.output_dir or runs['coupled_schedule']/suffix).resolve();out.mkdir(parents=True,exist_ok=True)
    policies={name:(args.candidate_localization_sampling or 'resample') if name=='coupled_schedule' else 'resample' for name in runs}
    evaluations={name:evaluation_view(run,args.localization_rounds,policies[name]) for name,run in runs.items()}
    poses={name:camera_table(view['pose'],meta['frames']) for name,view in evaluations.items()}
    if args.localization_rounds is not None:
        for name,run in runs.items():
            saved=camera_table(run/'pose_final.txt',meta['frames']);train=records[name]['train_frames']
            np.testing.assert_allclose(poses[name][train],saved[train],atol=1e-9,rtol=0)
    all_poses=dict(easycolor_initial=camera_table(runs['legacy_schedule']/'pose_init.txt',meta['frames']),**poses)
    reprojection=evaluate_lidar_reprojections(out,meta,np.asarray(a['train_frames']),np.asarray(a['heldout_frames']),all_poses,labels=labels)
    # Evaluation-only far returns. Training range and LiDAR supervision are unchanged.
    mask_meta=dict(meta,preparation=dict(meta['preparation'],max_range=100.))
    measured=load_lidar_rays(mask_meta,None,split='test',max_scans=32,seed=1289)
    points=measured.origins+measured.directions*measured.ranges[:,None]
    width,height=meta['image_size'];k=np.asarray(meta['intrinsics'])
    selected=set(np.linspace(0,len(a['heldout_frames'])-1,4,dtype=int))
    rows,previews,crops,mask_views=[],[],[],[]
    for index,frame in enumerate(a['heldout_frames']):
        gt=read_image(meta,frame)
        predictions=[cv2.imread(str(view['images']/f'{frame:06d}.png')) for view in evaluations.values()]
        if any(p is None for p in predictions):raise FileNotFoundError(f'Frame {frame}')
        masks=[reference_masks(points,p[frame],k,width,height) for p in poses.values()]
        common=[np.logical_and.reduce([m[j] for m in masks]) for j in (0,1)]
        row=dict(frame=frame,near_pixels=int(common[0].sum()),far_pixels=int(common[1].sum()))
        for name,pred in zip(runs,predictions):
            mse=((pred.astype(float)-gt)/255.)**2
            similarity=ssim_map(pred,gt)
            for region,mask in zip(('near','far'),common):
                count=int(mask.sum())
                row[f'{name}_{region}_psnr_db']=float(-10*np.log10(max(float(mse[mask].mean()),1e-10))) if count>100 else None
                row[f'{name}_{region}_ssim']=float(similarity[mask].mean()) if count>100 else None
        rows.append(row)
        if index in selected:
            images=[gt,*predictions]
            names=['Ground truth',*labels.values()]
            previews.append(panel(frame,images,names))
            # Select the same far detail crop from ground-truth texture and common
            # LiDAR support only, never from either prediction.
            gray=cv2.cvtColor(gt,cv2.COLOR_BGR2GRAY).astype(float)/255
            gradient=np.hypot(cv2.Sobel(gray,cv2.CV_64F,1,0),cv2.Sobel(gray,cv2.CV_64F,0,1))
            score=cv2.boxFilter(gradient*common[1],-1,(192,192),normalize=False)
            score[:96]=score[-96:]=-1;score[:,:96]=score[:,-96:]=-1
            v,u=np.unravel_index(score.argmax(),score.shape)
            if common[1].sum()>100:
                crops.append(panel(frame,[im[v-96:v+96,u-96:u+96] for im in images],names))
                row.update(crop_u=int(u),crop_v=int(v))
            overlay=gt.copy();overlay[common[0]]=(overlay[common[0]]*.5+np.array([0,255,0])*.5).astype(np.uint8)
            overlay[common[1]]=(overlay[common[1]]*.5+np.array([255,0,255])*.5).astype(np.uint8)
            mask_views.append(panel(frame,[gt,overlay],['Ground truth','Near green / far magenta']))
    # Optional crop fields are added after scoring; give every CSV row the same keys.
    for row in rows:row.setdefault('crop_u',None);row.setdefault('crop_v',None)
    write_rows(out/'near_far_per_frame.csv',rows)
    write_image(out/'render.jpg',np.vstack(previews))
    if crops:write_image(out/'far_crops.jpg',np.vstack(crops))
    write_image(out/'evaluation_masks.jpg',np.vstack(mask_views))
    metrics={}
    for name in runs:
        metrics[name]={}
        for region in ('near','far'):
            for metric in ('psnr_db','ssim'):
                values=[r[f'{name}_{region}_{metric}'] for r in rows if r[f'{name}_{region}_{metric}'] is not None]
                metrics[name][f'{region}_{metric}']=float(np.mean(values)) if values else None
    arrays=[np.load(run/'comparison/lidar_arrays.npz') for run in runs.values()]
    for array in arrays[1:]:np.testing.assert_array_equal(arrays[0]['ranges'],array['ranges'])
    common=np.logical_and.reduce([array['support'] for array in arrays])
    normal_common=common & np.logical_and.reduce([array['truth_support'] for array in arrays])
    geometry={name:geometry_summary(x,common,normal_common)
        for name,x in zip(runs,arrays)}
    paired={}
    for region in ('near','far'):
        for metric in ('psnr_db','ssim'):
            keys=[f'{name}_{region}_{metric}' for name in runs]
            delta=np.asarray([row[keys[1]]-row[keys[0]] for row in rows if all(row[key] is not None for key in keys)])
            paired[f'{region}_{metric}']=dict(frames=len(delta),
                mean=float(delta.mean()) if len(delta) else None,
                median=float(np.median(delta)) if len(delta) else None,
                fraction_improved=float((delta>0).mean()) if len(delta) else None)
    report=dict(status='complete',runs={n:str(p) for n,p in runs.items()},labels=labels,
        experiment_scopes={n:records[n].get('experiment_scope','joint_map_training') for n in runs},
        color_layouts={n:records[n]['color_layout'] for n in runs},representation_control=args.allow_color_layout_change,
        camera_pixels={n:records[n].get('camera_pixels','legacy') for n in runs},camera_model_control=args.allow_camera_pixels_change,
        lidar_weights={n:records[n]['settings']['lidar_weight'] for n in runs},supervision_control=args.allow_lidar_weight_change,
        restored_prefix_control=args.allow_restored_prefix,
        localization_rounds=args.localization_rounds or next(iter(native_rounds)),
        pose_parameterization_control=args.allow_pose_parameterization_change,
        pose_safeguard_control=args.allow_pose_safeguard_change,
        pose_backend_control=args.allow_pose_backend_change,
        pose_photo_control=args.allow_pose_photo_change,
        camera_confidence_control=args.allow_camera_confidence_change,pose_update_policy_control=args.allow_pose_update_policy_change,
        ba_sampling_control=args.allow_ba_sampling_change,
        ba_sh_weights={n:records[n]['settings'].get('sh_weight',.25) for n in runs},ba_sh_weight_control=args.allow_ba_sh_weight_change,
        localization_sampling_policies=policies,localization_only_control=bool(args.candidate_localization_sampling),
        settings={n:records[n]['settings'] for n in runs},reprojection=reprojection,
        paired_reprojection_candidate_minus_reference=paired_reprojection_summary(out/'reprojection_per_frame.csv'),
        heldout_rendering={n:view['metrics'] for n,view in evaluations.items()},
        near_far_rendering=metrics,common_lidar_consistency=geometry,paired_candidate_minus_reference=paired,
        lidar_consistency_protocol='Agreement with heldout raw LiDAR returns and locally estimated normals under the same estimated trajectory. Sensor/trajectory errors remain; not independent ground-truth surface or mesh accuracy.',
        runtime={n:runtime_summary(p,records[n]) for n,p in runs.items()},
        final_voxels={n:json.loads((p/'evaluation.json').read_text())['voxels'] for n,p in runs.items()},
        mask_definition='Common raw heldout-LiDAR z-buffer support under all compared optimized query poses; near<20m,far30-100m; 3x3 splats. Not a dense semantic mask.',
        ssim_definition='Mean 11x11 sigma1.5 Gaussian SSIM at supported pixel centers; 5-pixel image border excluded',
        evaluation_lidar_scans=len(measured.scan_names),mean_near_pixels=float(np.mean([r['near_pixels'] for r in rows])),
        mean_far_pixels=float(np.mean([r['far_pixels'] for r in rows])))
    (out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
