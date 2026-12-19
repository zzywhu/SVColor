"""The released geometry schedule and the validated experimental continuation."""


def phase_settings(settings,completed_step):
    result=dict(settings);boundary=settings.get('stabilize_at')
    if boundary is None:return result
    if completed_step<boundary:
        result.update(freeze_topology=False,bind_hanging_nodes=False,face_mode='point',face_batch=4096,
            patch_position_weight=0.,patch_normal_weight=0.,surface_field_weight=0.,density_lr_final_scale=1.,
            echo_confidence=False,echo_prune=False)
    else:
        result['freeze_topology']=True
    return result


def phase_name(settings,completed_step):
    boundary=settings.get('stabilize_at')
    return 'bootstrap' if boundary is not None and completed_step<boundary else 'stable'
