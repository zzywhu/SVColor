"""Finish one explicitly started safeguard study; never launches training."""
import argparse
import csv
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import numpy as np
from scipy.spatial.transform import Rotation
from src.geosvr_training import worker_environment


def save(path, record):
    temporary=path.with_suffix('.tmp'); temporary.write_text(json.dumps(record,indent=2)+'\n'); temporary.replace(path)


def poses(path):
    data=np.loadtxt(path)
    result=np.repeat(np.eye(4)[None],len(data),axis=0)
    result[:,:3,:3]=Rotation.from_matrix(data[:,2:11].reshape(-1,3,3)).as_matrix()
    result[:,:3,3]=data[:,11:14]
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study',type=Path)
    parser.add_argument('--frames',type=int,nargs='+',default=[94,180,288,301,385],
                        help='Focused diagnostic queries, all excluded from cloud coloring')
    args=parser.parse_args()
    study_path=args.study.resolve(); study=json.loads(study_path.read_text())
    run=Path(study['candidate_run']); reference=Path(study['reference_run'])
    out=run/'pose_parameterization_comparison'; out.mkdir(exist_ok=True)
    path=out/'finalization.json'
    progress=dict(status='waiting',pid=os.getpid(),study=str(study_path),run=str(run),training_launches=0)
    save(path,progress)
    child=None
    def stop(signum,frame):raise KeyboardInterrupt('Finalization interrupted')
    signal.signal(signal.SIGTERM,stop)
    try:
        while True:
            study=json.loads(study_path.read_text())
            if study['status']=='complete':break
            if study['status'] in ('failed','stopped'):raise RuntimeError('Training/comparison study did not complete: '+study['status'])
            try:os.kill(study['pid'],0)
            except ProcessLookupError:raise RuntimeError('Study supervisor exited before reporting completion')
            time.sleep(10)
        comparison=json.loads((out/'summary.json').read_text())
        record=json.loads((run/'run.json').read_text())
        progress['status']='focused_reprojection'; save(path,progress)
        command=[record['command'][0],'-u',str(ROOT/'scripts/compare_pose_outlier_reprojection.py'),
            '--reference-run',str(reference),'--candidate-run',str(run),
            '--reference-label',comparison['labels']['legacy_schedule'],'--candidate-label',comparison['labels']['coupled_schedule'],
            '--output-dir',str(out/'outlier_reprojection'),'--frames',*[str(i) for i in args.frames]]
        extra=comparison['runs'].get('additional_0')
        if extra:command+=['--additional-run','Direct camera',extra]
        with (run/'outlier_reprojection.log').open('w') as log:
            child=subprocess.Popen(command,cwd=record['checkout'],env=worker_environment(record),stdout=log,stderr=subprocess.STDOUT)
            if child.wait():raise RuntimeError('Focused reprojection failed; see outlier_reprojection.log')
        rows=list(csv.DictReader((out/'reprojection_per_frame.csv').open()))
        metrics=comparison['reprojection']['metrics']
        initial=poses(run/'pose_init.txt')
        initial_center=np.linalg.inv(initial)[:,:3,3]
        audits={}; scoring={}
        for name,directory in comparison['runs'].items():
            root=Path(directory); other=json.loads((root/'run.json').read_text())
            final=poses(root/'pose_final.txt')
            displacement=np.linalg.norm(np.linalg.inv(final)[:,:3,3]-initial_center,axis=1)
            angle=np.rad2deg(Rotation.from_matrix(final[:,:3,:3]@initial[:,:3,:3].transpose(0,2,1)).magnitude())
            train=np.asarray(other['train_frames'])
            audits[name]=dict(median_train_change_m=float(np.median(displacement[train])),
                max_train_change_m=float(max(displacement[train])),all_changes_over_half_m=int((displacement>.5).sum()),
                selected=[dict(frame=i,position_change_m=float(displacement[i]),rotation_change_deg=float(angle[i])) for i in args.frames])
            delta=np.array([float(row[name+'_psnr_common_db'])-float(row['easycolor_initial_psnr_common_db']) for row in rows])
            scoring[name]=dict(reprojection_psnr_db=metrics[name+'_psnr_common_db'],
                heldout_rendering=comparison['heldout_rendering'][name],
                improved_vs_init=int((delta>0).sum()),worse_vs_init=int((delta<0).sum()),
                mean_gain_vs_init_db=float(delta.mean()))
        composition_error=None
        if record['settings'].get('pose_parameterization','camera')=='extrinsic-body':
            composition=dict(np.load(run/'camera_factorization.npz'))
            final=poses(run/'pose_final.txt')
            composition_error=float(abs(composition['shared_extrinsic']@composition['auxiliary_world_to_lidar']-final).max())
            if composition_error>1e-8:raise RuntimeError('Camera factorization no longer composes')
        diagnostics=[]
        diagnostic_path=run/('shared_surface_frames.jsonl' if record['settings'].get('pose_backend')=='shared-surface' else 'pose_frame_updates.jsonl')
        for line in diagnostic_path.read_text().splitlines() if diagnostic_path.exists() else []:
            item=json.loads(line)
            diagnostics.append(dict(step=item['step'],frames=[row for row in item['frames'] if row['frame'] in args.frames]))
        (out/'selected_frame_history.json').write_text(json.dumps(diagnostics,indent=2)+'\n')
        whitelist_audit=None
        if (run/'camera_confidence.jsonl').exists():
            confidence=[]
            previous_whitelist=set(record['train_frames']);violations=[];counts=[]
            for line in (run/'camera_confidence.jsonl').read_text().splitlines():
                item=json.loads(line)
                confidence.append(dict(step=item['step'],summary=item['summary'],frames=[row for row in item['frames'] if row['frame'] in args.frames]))
                if item.get('mode')=='hard':
                    violations.extend(dict(step=item['step'],frame=row['frame'],visits=row['previous_map_visits'])
                        for row in item['frames'] if row['frame'] not in previous_whitelist and row['previous_map_visits']>0)
                    previous_whitelist=set(item['summary']['whitelist_frames'])
                    counts.append(dict(step=item['step'],whitelisted=len(previous_whitelist),
                        rejected=item['summary']['rejected_frames'],fit_rejected=item['summary']['fit_patch_rejected']))
            (out/'selected_camera_confidence_history.json').write_text(json.dumps(confidence,indent=2)+'\n')
            if counts:
                whitelist_audit=dict(source_sampling_violations=violations,rounds=counts,
                    scope='Per-BA source visitation counts; final map-only tail is stored in checkpoint controller visits')
                if violations:raise RuntimeError('A rejected camera was sampled for map training')
        lookahead_audit=None
        if (run/'lookahead_rgb.jsonl').exists():
            lookahead=[json.loads(line) for line in (run/'lookahead_rgb.jsonl').read_text().splitlines()]
            bad=[dict(step=row['step'],frame=c['frame']) for row in lookahead for c in row['cameras']
                if c['accepted'] and not c['candidate']<c['before']]
            if bad:raise RuntimeError('Accepted pose did not reduce full-image RGB loss')
            (out/'selected_lookahead_rgb_history.json').write_text(json.dumps([
                dict(step=row['step'],interval=row['interval'],planned=len(row['frames']),accepted=row['accepted'],
                    cameras=[c for c in row['cameras'] if c['frame'] in args.frames]) for row in lookahead],indent=2)+'\n')
            lookahead_audit=dict(rounds=len(lookahead),accepted_rgb_violations=bad,
                accepted_per_round=[r['accepted'] for r in lookahead],
                planned_per_round=[len(r['frames']) for r in lookahead],
                native_sampling_audits=[r['previous_sampling_audit'] for r in lookahead if r['previous_sampling_audit']],
                final_sampling_audit=json.loads((run/'lookahead_rgb_tail.json').read_text()))
        sampling_audit=None
        if (run/'ba_sampling.jsonl').exists():
            sampling=[json.loads(line) for line in (run/'ba_sampling.jsonl').read_text().splitlines()]
            selected=[]
            for row in sampling:
                selected.append(dict(step=row['step'],mode=row.get('mode','lidar-supported'),patches=row['patches'],mass_rays=row.get('mass_rays'),
                    mass_passed=row.get('mass_passed'),movable_cameras=len(row['ba_movable_frames']),
                    weighted_patch_equivalent=row.get('weighted_patch_equivalent'),
                    weighted_sh_ray_equivalent=row.get('weighted_sh_ray_equivalent'),
                    frames=[dict(frame=frame,source_patches=row['source_patches'][i],groups=row['endpoint_groups'][i],
                                 movable=frame in row['ba_movable_frames'])
                            for i,frame in enumerate(record['train_frames']) if frame in args.frames]))
            (out/'selected_ba_sampling_history.json').write_text(json.dumps(selected,indent=2)+'\n')
            bank=run/'lidar_sampling_bank.json'
            sampling_audit=dict(rounds=len(sampling),total_sampling_seconds=sum(r['sampling_seconds'] for r in sampling),
                mode=record['settings'].get('ba_sampling','baseline'),
                bank=json.loads(bank.read_text()) if bank.exists() else None,history=selected)
        result=dict(status='complete',labels=comparison['labels'],runs=comparison['runs'],
            controls=record['settings'],native_steps=record['training_updates'],
            physical_lidar_trajectory='fixed',independent_cloud_coloring=True,
            common_mask_coverage=metrics['common_coverage'],metrics=scoring,
            paired_candidate_minus_reference=comparison['paired_reprojection_candidate_minus_reference'],
            pose_changes_are_not_ground_truth_errors=True,pose_changes=audits,
            focused_reprojection=json.loads((out/'outlier_reprojection/summary.json').read_text()),
            comparison_recovery=study.get('comparison_recovery'),
            composition_max_error=composition_error,formal_default_changed=False,hard_whitelist_audit=whitelist_audit,
            lookahead_rgb_audit=lookahead_audit,ba_sampling_audit=sampling_audit,
            scope=('Baseline random/texture BA drawn inside valid rendered camera-Z depth <=30m; same restriction in heldout localization; native map training and RGB rollback unchanged'
                   if record['settings'].get('ba_sampling','baseline')=='rendered-depth' else
                   'Promoted shared-E look-ahead RGB baseline with training-LiDAR finite-plane support, independent occlusion, native rendered-depth agreement and stratification; return-mass policy recorded in ba_sampling_audit.bank.config. Geometry loss, map training, view-pair graph and heldout localization unchanged. Sampling bundle control, not isolated component attribution.'
                   if record['settings'].get('ba_sampling','baseline')=='lidar-supported' else
                   'Shared-E gray BA on the exact upcoming native camera-order set, three LM attempts, then per-camera native full-image MSE+SSIM rollback. Native sampling and heldout localization unchanged. SpaRV-inspired schedule/acceptance control, not a full SpaRV reproduction.'
                   if record['settings'].get('pose_update_policy','baseline')=='lookahead-rgb' else
                   'Gray BA with one diagnostic coarse LM attempt, patch/SH-ray MAD rejection and independent per-camera step checks; only hard-whitelisted cameras and neighbors fit the map; excluded cameras remain available for BA recovery; all-view coverage statistics retained; combined intervention, not component attribution'
                   if record['settings'].get('camera_confidence','off')=='hard' else
                   'Formal gray camera BA unchanged; confidence diagnostics weight map-camera sampling and filter native map NCC neighbors; anomalous views remain in BA; all-view coverage statistics retained; not ground-truth confidence'
                   if record['settings'].get('camera_confidence','off')=='adaptive' else
                   'Native-surface7x7planar squared NCC replaces five-sample gray pose factors; sigma0.2; SH ray factors,physical LiDAR and native map training unchanged; changes both patch support and metric,not a normalization-only ablation'
                   if record['settings'].get('pose_photo','gray')=='ncc' else
                   'Corner SH0 interpolation plus per-voxel higher SH, including spatial color derivatives in frozen-field ray pose factors; pairwise BA and physical LiDAR unchanged'
                   if record['color_layout']=='corner_sh0' else
                   'Shared LiDAR-reference voxel surface BA: joint free-camera SE3, active corner densities and temporary shared appearance; physical LiDAR fixed'
                   if record['settings'].get('pose_backend')=='shared-surface' else
                   'Joint bundle test of observation normalization, robust relative correction priors and independent patch acceptance; cannot attribute a gain to any one component without ablation.'))
        if record['settings'].get('sh_weight',.25)==0:
            result['scope']='Only sparse SH RGB pose factor disabled during BA; gray patches, sampling, native SH/color map training and full-image RGB rollback retained. '+result['scope']
        save(out/'validation_summary.json',result)
        state_path=ROOT/'TASK_STATE.json'; state=json.loads(state_path.read_text())
        if state.get('active_run',{}).get('output')==str(run):
            state['active_run'].update(status='complete',last_observed_iteration=record['final_iteration'])
            key=('ba_sh_ablation_comparison' if record['settings'].get('sh_weight',.25)==0 else
                 'render_depth_sampling_comparison' if record['settings'].get('ba_sampling','baseline')=='rendered-depth' else
                 'lidar_ba_sampling_comparison' if record['settings'].get('ba_sampling','baseline')=='lidar-supported' else
                 'lookahead_rgb_comparison' if record['settings'].get('pose_update_policy','baseline')=='lookahead-rgb' else
                 'hard_camera_filter_comparison' if record['settings'].get('camera_confidence','off')=='hard' else
                 'camera_confidence_comparison' if record['settings'].get('camera_confidence','off')=='adaptive' else
                 'ncc_pose_comparison' if record['settings'].get('pose_photo','gray')=='ncc' else
                 'corner_sh0_comparison' if record['color_layout']=='corner_sh0' else
                 'shared_surface_comparison' if record['settings'].get('pose_backend')=='shared-surface' else 'pose_safeguard_comparison')
            state.setdefault(key,{}).update(status='complete',summary=str(out/'validation_summary.json'))
            save(state_path,state)
        progress.update(status='complete',summary=str(out/'validation_summary.json')); save(path,progress)
        print(json.dumps(progress,indent=2),flush=True)
    except BaseException as error:
        if child is not None and child.poll() is None:
            child.terminate()
            try:child.wait(timeout=15)
            except subprocess.TimeoutExpired:child.kill(); child.wait()
        progress.update(status='stopped' if isinstance(error,KeyboardInterrupt) else 'failed',error=str(error))
        save(path,progress); raise


if __name__=='__main__':main()
