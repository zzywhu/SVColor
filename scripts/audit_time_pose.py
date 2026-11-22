"""Audit saved camera/time composition without loading or changing the field."""
import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from src.dataloader.reader_easycolor import read_trajectory
from src.trajectory_time_pose import FixedTrajectory, ExtrinsicTimePoses


def read_poses(path):
    data = np.loadtxt(path)
    poses = np.repeat(np.eye(4)[None], len(data), axis=0)
    poses[:, :3, :3] = Rotation.from_matrix(data[:, 2:11].reshape(-1, 3, 3)).as_matrix()
    poses[:, :3, 3] = data[:, 11:14]
    return poses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--reference-run', type=Path, action='append', default=[])
    args = parser.parse_args()
    run = args.run.resolve()
    record = json.loads((run/'run.json').read_text())
    meta = json.loads((run/'input_manifest.json').read_text())
    cal = yaml.safe_load(Path(meta['calibration_source']).read_text())['extrin_calib']
    body_from_lidar = np.eye(4)
    body_from_lidar[:3, :3] = Rotation.from_matrix(np.asarray(cal.get('extrinsic_R', np.eye(3))).reshape(3,3)).as_matrix()
    body_from_lidar[:3, 3] = cal.get('extrinsic_T', [0, 0, 0])
    times, trajectory = read_trajectory(Path(meta['source'])/'lidar_poses.txt')
    saved = dict(np.load(run/'camera_time_factorization.npz'))
    parameter = ExtrinsicTimePoses(FixedTrajectory(times, trajectory, body_from_lidar),
        saved['timestamps'], saved['initial_extrinsic'], record['train_frames'],
        record['settings']['time_shift_bound'], record['settings']['time_step_bound'])
    parameter.load_state_dict(saved)
    generated = parameter.compose()
    final = read_poses(run/'pose_final.txt')
    if not np.allclose(generated, final, atol=1e-8, rtol=0):
        raise ValueError('Saved cameras do not compose from the fixed trajectory and saved times')
    initial = read_poses(run/'pose_init.txt')
    poses = dict(time_model=final)
    for index, reference in enumerate(args.reference_run):
        other = json.loads((reference/'run.json').read_text())
        if any(record[key] != other[key] for key in ('pose_sha256', 'train_frames', 'heldout_frames')):
            raise ValueError('Mismatched pose inputs or split')
        poses[f'reference_{index}'] = read_poses(reference/'pose_final.txt')
    train = np.asarray(record['train_frames']); test = np.asarray(record['heldout_frames'])
    initial_centres = np.linalg.inv(initial)[:, :3, 3]
    shifts = {key: np.linalg.norm(np.linalg.inv(value)[:, :3, 3]-initial_centres, axis=1) for key, value in poses.items()}
    angles = {key: np.rad2deg(Rotation.from_matrix(value[:, :3, :3] @ initial[:, :3, :3].transpose(0, 2, 1)).magnitude())
              for key, value in poses.items()}
    _, twist = parameter.trajectory.sample(saved['times'])
    rows = []
    for frame in range(len(final)):
        row = dict(frame=frame, split='train' if frame in train else 'heldout',
            image_timestamp=float(saved['timestamps'][frame]),
            query_timestamp=float(parameter.trajectory.epoch+saved['times'][frame]),
            initial_offset_s=float(saved['initial_offsets'][frame]), offset_s=float(saved['offsets'][frame]),
            offset_update_s=float(saved['offset_updates'][frame]),
            time_at_bound=bool(saved['times'][frame]-parameter.lower[frame]<1e-6 or parameter.upper[frame]-saved['times'][frame]<1e-6),
            body_linear_speed_mps=float(np.linalg.norm(twist[frame, 3:])),
            body_angular_speed_degps=float(np.rad2deg(np.linalg.norm(twist[frame, :3]))))
        for key in poses:
            row[f'{key}_camera_change_m'] = float(shifts[key][frame])
            row[f'{key}_camera_rotation_deg'] = float(angles[key][frame])
        rows.append(row)
    out = run/'pose_parameterization_comparison'
    out.mkdir(exist_ok=True)
    with (out/'camera_time_per_frame.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    delta_extrinsic = saved['extrinsic'] @ np.linalg.inv(saved['initial_extrinsic'])
    summary = dict(physical_lidar_trajectory='fixed', composition_max_matrix_error=float(abs(generated-final).max()),
        time_offset_note='Offset is query time minus image time. Update is relative to the initial nearest LiDAR association; endpoint association offsets are included explicitly.',
        independent_training_time_variables=len(train), shared_extrinsic_variables=6,
        prior='Existing camera pose priors only; no additional time prior',
        time_shift_bound_s=parameter.max_time_shift, time_step_bound_s=parameter.max_time_step,
        camera_change_is_not_truth_error=True,
        extrinsic_left_update_rotation_deg=float(np.rad2deg(Rotation.from_matrix(delta_extrinsic[:3,:3]).magnitude())),
        extrinsic_left_update_translation_m=float(np.linalg.norm(delta_extrinsic[:3,3])),
        time_order_inversions=np.flatnonzero(np.diff(saved['times'])<0).tolist(),
        frames_at_time_bound=[row['frame'] for row in rows if row['time_at_bound']],
        median_abs_time_update_s=float(np.median(abs(saved['offset_updates'][train]))),
        max_abs_time_update_s=float(max(abs(saved['offset_updates']))),
        camera_changes={key:dict(median_train_m=float(np.median(value[train])),max_train_m=float(max(value[train])),
            train_changes_over_half_m=int((value[train]>.5).sum()),median_heldout_m=float(np.median(value[test]))) for key,value in shifts.items()},
        selected_frames=[rows[frame] for frame in (94,180,288,301,385)],
        reference_runs=[str(path.resolve()) for path in args.reference_run])
    (out/'camera_time_audit.json').write_text(json.dumps(summary,indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    elapsed = parameter.image_times-parameter.image_times[0]
    figure, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True, constrained_layout=True)
    names = dict(time_model='Shared extrinsic + time', reference_0='Direct camera', reference_1='Shared extrinsic + free pose')
    for key in poses:
        axes[0].plot(elapsed, shifts[key], label=names.get(key, key), linewidth=1.)
    axes[0].set_ylabel('Camera center change (m)')
    axes[0].legend(fontsize=8)
    axes[0].set_title('Change from raw initial cameras; magnitude is not ground-truth error')
    axes[1].plot(elapsed, saved['offset_updates'], color='tab:blue', linewidth=1.)
    axes[1].scatter(elapsed[test], saved['offset_updates'][test], color='tab:orange', s=9, label='Heldout (scalar localization)')
    axes[1].fill_between(elapsed, parameter.lower-parameter.initial_query_times,
        parameter.upper-parameter.initial_query_times, alpha=.12, color='tab:blue', label='Allowed time range')
    axes[1].set_ylabel('Time update (s)'); axes[1].legend(fontsize=8)
    axes[2].plot(elapsed, saved['initial_offsets'], linewidth=1., label='Initial nearest association')
    axes[2].plot(elapsed, saved['offsets'], linewidth=1., label='Optimized query - image time')
    axes[2].set_ylabel('Total offset (s)'); axes[2].set_xlabel('Image time from sequence start (s)')
    axes[2].legend(fontsize=8)
    for axis in axes:
        axis.grid(alpha=.2)
    figure.savefig(out/'camera_time_offsets.png', dpi=160)
    plt.close(figure)
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    main()
