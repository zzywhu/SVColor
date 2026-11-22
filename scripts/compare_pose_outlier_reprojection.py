"""Compare selected pose frames using independent other-training-image coloring.

The queried frames are excluded from every colored cloud. No pose, field,
LiDAR trajectory or official evaluation is changed by this diagnostic.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from src.dataloader.pose_inputs import camera_table
from src.shared_svraster_eval import evaluate_lidar_reprojections


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-run',type=Path,required=True)
    parser.add_argument('--candidate-run',type=Path,required=True)
    parser.add_argument('--frames',type=int,nargs='+',default=[94,180,288,301,385])
    parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--candidate-label',default='Factorized camera')
    parser.add_argument('--reference-label',default='Direct camera')
    parser.add_argument('--additional-run',nargs=2,action='append',default=[],metavar=('LABEL','PATH'))
    args=parser.parse_args()
    reference=args.reference_run.resolve();candidate=args.candidate_run.resolve()
    roots=[reference,candidate,*[Path(path).resolve() for _,path in args.additional_run]]
    records=[json.loads((root/'run.json').read_text()) for root in roots]
    if any(record['status']!='complete' or record['lidar_trajectory']!='fixed' for record in records):
        parser.error('Requires completed runs with the same fixed physical LiDAR trajectory')
    for key in ('pose_sha256','train_frames','heldout_frames'):
        if any(records[0][key]!=other[key] for other in records[1:]):raise ValueError(f'Mismatched {key}')
    manifests=[json.loads((root/'input_manifest.json').read_text()) for root in roots]
    for key in ('source','calibration_sha256','trajectory_sha256','intrinsics','image_size'):
        if any(manifests[0][key]!=other[key] for other in manifests[1:]):raise ValueError(f'Mismatched {key}')
    meta=manifests[0];test=np.asarray(list(dict.fromkeys(args.frames)))
    if (test<0).any() or (test>=len(meta['frames'])).any():parser.error('Frame index out of range')
    train=np.setdiff1d(records[0]['train_frames'],test)
    poses=dict(easycolor_initial=camera_table(reference/'pose_init.txt',meta['frames']),
               reference=camera_table(reference/'pose_final.txt',meta['frames']),
               candidate=camera_table(candidate/'pose_final.txt',meta['frames']))
    labels={'reference':args.reference_label,'candidate':args.candidate_label}
    for index,(label,path) in enumerate(args.additional_run):
        name=f'additional_{index}'
        poses[name]=camera_table(Path(path).resolve()/'pose_final.txt',meta['frames'])
        labels[name]=label
    out=(args.output_dir or candidate/'pose_parameterization_comparison/outlier_reprojection').resolve()
    out.mkdir(parents=True,exist_ok=False)
    report=evaluate_lidar_reprojections(out,meta,train,test,poses,
        labels=labels)
    report.update(reference_run=str(reference),candidate_run=str(candidate),
        query_frames=test.tolist(),excluded_from_coloring=test.tolist(),coloring_frame_count=len(train),
        additional_runs=[dict(label=label,path=str(Path(path).resolve())) for label,path in args.additional_run],
        diagnostic_only=True,field_updates=0,pose_files_unchanged=True,
        scope='Queries may include original training frames, but their images never color these clouds. Not a new heldout-NVS split or absolute pose truth.')
    (out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
