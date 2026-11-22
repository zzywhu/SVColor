"""Create a separate GeoSVR checkout and add only explicit SVColor hooks."""
import hashlib
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT/'third_party/GeoSVR'
DESTINATION = ROOT/'third_party/GeoSVR_BA'
PINNED_COMMIT = '44bf7e74471e4cbeb2a11a7f86870208a2861bd1'


def hooks(source):
    edits = [
        ('    tr_cam_indices = compute_iter_idx(len(tr_cams), cfg.procedure.n_iter)\n',
         '''    scene_hooks = None
    if os.environ.get('SVCOLOR_GEOSVR_SETTINGS'):
        from src.geosvr_ba import GeoSVColor
        scene_hooks = GeoSVColor.from_file(os.environ['SVCOLOR_GEOSVR_SETTINGS'])
        scene_hooks.initialize(data_pack)
'''),
        ('    first_iter = loaded_iter if loaded_iter else 1\n',
         '''    if scene_hooks is not None:
        scene_hooks.bind_model(voxel_model)
        if loaded_iter:
            first_iter = loaded_iter + 1
        scene_hooks.configure_schedule(voxel_model, cfg, first_iter)
'''),
        ('        # Backward to get gradient of current iteration\n        voxel_model.optimizer.zero_grad(set_to_none=True)\n        # if iteration > cfg.regularizer.multi_view_weight_from_iter:',
         None),
    ]
    for anchor, addition in edits[:2]:
        if source.count(anchor) != 1:
            raise ValueError('Upstream initialization anchor changed')
        source = source.replace(anchor, anchor+'    # BEGIN SVCOLOR GEOSVR HOOK\n'+addition+'    # END SVCOLOR GEOSVR HOOK\n')
    anchor = '    subdivide_scale = cfg.procedure.subdivide_target_scale ** (1 / remain_subdiv_times)\n'
    source = source.replace(anchor, '''    # BEGIN SVCOLOR GEOSVR HOOK
    if scene_hooks is not None and remain_subdiv_times == 0:
        remain_subdiv_times = 1  # No future subdivision; avoid an unused division by zero on resume.
    # END SVCOLOR GEOSVR HOOK
'''+anchor)
    anchor = '        # Backward to get gradient of current iteration\n        voxel_model.optimizer.zero_grad(set_to_none=True)\n        # if iteration > cfg.regularizer.multi_view_weight_from_iter:'
    if source.count(anchor) != 1:
        raise ValueError('Upstream regularization anchor changed')
    source = source.replace(anchor, '''        # BEGIN SVCOLOR GEOSVR HOOK
        if scene_hooks is not None:
            reg_loss = scene_hooks.add_lidar_loss(voxel_model, iteration, reg_loss)
        # END SVCOLOR GEOSVR HOOK
'''+anchor)
    anchor='        if iteration in cfg.optimizer.lr_decay_ckpt:\n'
    assert source.count(anchor)==1
    source=source.replace(anchor,'''        # BEGIN SVCOLOR GEOSVR HOOK
        if scene_hooks is not None:
            scene_hooks.advance_schedule(voxel_model, iteration, tr_cam_indices[iteration-1])
        # END SVCOLOR GEOSVR HOOK
'''+anchor)
    anchor='        # Recompute sh from cameras\n'
    assert source.count(anchor)==1
    source=source.replace(anchor,'''        # BEGIN SVCOLOR GEOSVR HOOK
        if scene_hooks is not None:
            scene_hooks.advance_color_schedule(voxel_model, iteration)
        # END SVCOLOR GEOSVR HOOK
'''+anchor)
    anchor='        # Increase the degree of SH by one up to a maximum degree\n'
    assert source.count(anchor)==1
    source=source.replace(anchor,'''        # BEGIN SVCOLOR GEOSVR HOOK
        if scene_hooks is not None:
            tr_cam_indices[iteration-1] = scene_hooks.select_map_camera(iteration, tr_cam_indices[iteration-1])
        # END SVCOLOR GEOSVR HOOK
'''+anchor)
    anchor='            nearest_cam = None if len(cam.nearest_id) == 0 else tr_cams[random.sample(cam.nearest_id,1)[0]]\n'
    assert source.count(anchor)==1
    source=source.replace(anchor,anchor+'''            # BEGIN SVCOLOR GEOSVR HOOK
            if scene_hooks is not None:
                nearest_cam = scene_hooks.select_map_neighbor(cam, tr_cams, nearest_cam)
            # END SVCOLOR GEOSVR HOOK
''')
    anchor='        if need_pruning or need_subdividing:\n            stat_pkg = voxel_model.compute_training_stat(camera_lst=tr_cams)\n'
    assert source.count(anchor)==1
    source=source.replace(anchor,'''        # BEGIN SVCOLOR GEOSVR HOOK
        if scene_hooks is not None:
            need_pruning, need_subdividing = scene_hooks.adaptation_flags(iteration, need_pruning, need_subdividing)
        # END SVCOLOR GEOSVR HOOK
'''+anchor)
    anchor='            voxel_model.pruning(prune_mask)\n'
    assert source.count(anchor)==1
    source=source.replace(anchor,'''            # BEGIN SVCOLOR GEOSVR HOOK
            if scene_hooks is not None:
                prune_mask = scene_hooks.filter_prune(voxel_model, prune_mask, iteration)
            # END SVCOLOR GEOSVR HOOK
'''+anchor)
    anchor = '        # End processing time tracking of this iteration\n'
    if source.count(anchor) != 1:
        raise ValueError('Upstream pose anchor changed')
    source = source.replace(anchor, '''        # BEGIN SVCOLOR GEOSVR HOOK
        if scene_hooks is not None:
            scene_hooks.update_poses(voxel_model, data_pack, iteration, camera_order=tr_cam_indices)
            scene_hooks.preview(voxel_model, tr_cams, iteration)
        # END SVCOLOR GEOSVR HOOK
'''+anchor)
    anchor = '\ndef training_report('
    checkpoint_anchor='                    voxel_model.optimizer_save_iteration(iteration)\n'
    assert source.count(checkpoint_anchor)==1
    source=source.replace(checkpoint_anchor,checkpoint_anchor+'''                # BEGIN SVCOLOR GEOSVR HOOK
                if scene_hooks is not None:
                    scene_hooks.save_training_state(voxel_model, iteration, tr_cam_indices, remain_subdiv_times, subdivide_scale, subdivide_prop)
                # END SVCOLOR GEOSVR HOOK
''')
    loop_anchor='    for iteration in iter_rng:\n'
    assert source.count(loop_anchor)==1
    source=source.replace(loop_anchor,'''    # BEGIN SVCOLOR GEOSVR HOOK
    if scene_hooks is not None:
        tr_cam_indices, remain_subdiv_times, subdivide_scale, subdivide_prop = scene_hooks.restore_loop_state(
            voxel_model, tr_cam_indices, remain_subdiv_times, subdivide_scale, subdivide_prop, cfg)
    # END SVCOLOR GEOSVR HOOK
'''+loop_anchor)
    source = source.replace(anchor, '''    # BEGIN SVCOLOR GEOSVR HOOK
    if scene_hooks is not None:
        scene_hooks.finalize(voxel_model, data_pack)
    # END SVCOLOR GEOSVR HOOK
'''+anchor)
    return source


def strip_hooks(source):
    return re.sub(r'^ +# BEGIN SVCOLOR GEOSVR HOOK\n.*?^ +# END SVCOLOR GEOSVR HOOK\n',
                  '', source, flags=re.M | re.S)


def prepare():
    if not (UPSTREAM/'train.py').is_file():
        raise FileNotFoundError(f'Missing GeoSVR checkout: {UPSTREAM}; see README.md')
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=UPSTREAM, text=True).strip()
    if commit != PINNED_COMMIT:
        raise ValueError(f'Unexpected GeoSVR revision {commit}; expected {PINNED_COMMIT}')
    if not DESTINATION.exists():
        subprocess.run(['git', 'clone', '--shared', str(UPSTREAM), str(DESTINATION)], check=True)
    original = (UPSTREAM/'train.py').read_text()
    modified = hooks(original)
    assert strip_hooks(modified) == original, 'Hooks changed upstream training logic'
    (DESTINATION/'train.py').write_text(modified)
    return dict(upstream=str(UPSTREAM), checkout=str(DESTINATION),
                commit=commit,
                upstream_train_sha256=hashlib.sha256(original.encode()).hexdigest(),
                modified_train_sha256=hashlib.sha256(modified.encode()).hexdigest(),
                upstream_unchanged_outside_hooks=True)


if __name__ == '__main__':
    print(prepare())
