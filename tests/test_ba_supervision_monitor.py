from scripts.monitor_ba_sampling import build_rows,read_events


def test_monitor_separates_planned_supported_accepted_and_heldout_queries():
    baseline=[dict(step=1000,patches=100,sh_rays=60)]
    event=dict(step=1000,patches=70,sh_rays=65,seconds=4.,
        ba_sampling=dict(weighted_patch_equivalent=55.,weighted_sh_ray_equivalent=50.,
            ba_movable_frames=[94,175],source_patches=[20,16,3],endpoint_groups=[30,25,4]),
        lookahead_rgb=dict(frames=[94,175,182],accepted=1,cameras=[dict(frame=94,accepted=True),dict(frame=175,accepted=False)]))
    rows,frames=build_rows([event],baseline,[94,175,182],[94,175,176,182])
    assert rows[0]['planned_cameras']==3 and rows[0]['movable_cameras']==2 and rows[0]['rgb_accepted_cameras']==1
    assert rows[0]['planned_cameras_with_six_groups']==2
    assert rows[0]['weighted_patch_ratio']==.55 and rows[0]['coverage_warnings']=='movable_fraction'
    assert rows[0]['insufficient_planned_frames']=='182'
    assert frames[2]['role']=='heldout_query' and frames[2]['independent_groups'] is None
    assert frames[3]['independent_groups']==4 and not frames[3]['movable']


def test_monitor_tracks_skipped_ba_and_ignores_partial_appends(tmp_path):
    path=tmp_path/'updates.jsonl';path.write_text('{"step":1000,"skipped":"No visible patches"}\n{"step":1500')
    events=read_events(path);assert len(events)==1
    rows,frames=build_rows(events,[dict(step=1000,patches=100,sh_rays=50,lookahead_rgb=dict(frames=[94,175]))],
        [94,175],[94])
    assert rows[0]['patches']==0 and rows[0]['movable_cameras']==0
    assert rows[0]['skipped']=='No visible patches' and 'patch_ratio' in rows[0]['coverage_warnings']
    assert frames[0]['independent_groups'] is None


def test_deliberately_disabled_sh_is_not_observation_starvation():
    event=dict(step=1000,patches=100,sh_rays=0,ba_sh_weight=0,
        ba_sampling=dict(weighted_patch_equivalent=100.,ba_movable_frames=[94],endpoint_groups=[30]),
        lookahead_rgb=dict(frames=[94],accepted=1,cameras=[dict(frame=94,accepted=True)]))
    rows,_=build_rows([event],[dict(step=1000,patches=100,sh_rays=50)],[94],[94])
    assert rows[0]['sh_ratio']==0 and rows[0]['coverage_warnings']==''


def test_baseline_sampling_has_no_group_diagnostics_but_preserves_planned_variables():
    event=dict(step=1000,patches=100,sh_rays=0,ba_sh_weight=0,
        lookahead_rgb=dict(frames=[94,175],accepted=1,cameras=[dict(frame=94,accepted=True)]))
    rows,frames=build_rows([event],[dict(step=1000,patches=100,sh_rays=50)],[94,175],[94])
    assert rows[0]['movable_cameras']==2 and rows[0]['planned_cameras_with_six_groups'] is None
    assert rows[0]['weighted_patch_equivalent']==100 and rows[0]['coverage_warnings']==''
    assert frames[0]['independent_groups'] is None
