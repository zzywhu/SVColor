import pytest
from src.geometry_schedule import phase_settings,phase_name
from src.pure_geometry_training import options


def test_formal_defaults_reproduce_validated_bootstrap_and_stable_phases():
    a=options([],formal=True);settings=vars(a)
    assert a.profile=='stable' and a.steps==10000 and a.resume_run is None
    assert a.refine_steps==[2000,4500] and a.stabilize_at==5000
    assert a.initial_level==8 and not a.echo_confidence and not a.echo_prune
    coarse=phase_settings(settings,0);steady=phase_settings(settings,5000)
    assert not coarse['freeze_topology'] and not coarse['bind_hanging_nodes']
    assert coarse['face_mode']=='point' and coarse['face_batch']==4096
    assert coarse['patch_position_weight']==coarse['surface_field_weight']==0
    assert coarse['density_lr_final_scale']==1
    assert steady['freeze_topology'] and steady['bind_hanging_nodes']
    assert steady['face_mode']=='patch' and steady['face_batch']==32768
    assert steady['patch_position_weight']==.2 and steady['patch_normal_weight']==1
    assert steady['surface_field_weight']==1 and steady['density_lr_final_scale']==.1
    assert phase_name(settings,4999)=='bootstrap' and phase_name(settings,5000)=='stable'
    assert settings['surface_field_weight']==1  # Runtime phases never mutate configuration.


def test_experiments_explicitly_bypass_formal_yaml():
    a=options(['--profile','experimental'],formal=True)
    assert a.steps==4000 and a.stabilize_at is None and not a.bind_hanging_nodes
    assert a.config_files==[]


def test_geometry_config_overrides_and_schema(tmp_path):
    config=tmp_path/'geometry.yaml';config.write_text('steps: 12000\npatch_normal_weight: 0.7\n')
    a=options(['--config',str(config),'--steps','11000','--sequence','Campus'],formal=True)
    assert a.steps==11000 and a.patch_normal_weight==.7 and a.sequence=='Campus'
    config.write_text('not_a_geometry_option: 1\n')
    with pytest.raises(SystemExit):options(['--config',str(config)],formal=True)
    config.write_text('steps: 1.2\n')
    with pytest.raises(SystemExit):options(['--config',str(config)],formal=True)


def test_resume_enters_stable_phase_and_bad_phase_order_is_rejected():
    a=options(['--resume-run','example','--resume-step','5000'],formal=True)
    assert phase_settings(vars(a),a.resume_step)['freeze_topology']
    with pytest.raises(SystemExit):options(['--stabilize-at','4500'],formal=True)
