import numpy as np
import pytest

from src.pure_geometry_helpers import supported_cells,probe_transforms,geometry_mask,LiDARCellSupport,select_scan_rows,supported_normal_consistency,return_band
from src.pure_geometry_training import options


def test_pure_geometry_defaults_keep_native_appearance_and_pose_out_of_training():
    args=options([])
    assert args.steps==4000 and args.refine_at==2000 and args.batch==8192
    assert args.max_train_scans is None and args.initial_level==8
    assert args.normal_weight==.01 and args.lidar_normal_weight==3. and args.rectify_weight==0
    assert args.normal_tolerance_deg==90.
    assert args.normal_reduction=='valid' and args.prune_every==500 and args.support_margin==0
    assert args.half_band==.15 and args.final_half_band==.03
    for argv in [['--steps','0'],['--normal-weight','nan'],['--initial-level','20']]:
        with pytest.raises(SystemExit):options(argv)


def test_longer_budget_can_preserve_the_complete_4000_step_return_band_schedule():
    reference=vars(options([]))
    longer=vars(options(['--steps','10000','--band-anneal-end','2000']))
    for step in range(1,4001):
        assert return_band(step,reference)==return_band(step,longer)
    assert return_band(500,longer)==.15
    assert return_band(2000,longer)==pytest.approx(.03)
    assert return_band(10000,longer)==return_band(4000,reference)
    with pytest.raises(SystemExit):options(['--band-anneal-end','500'])


def test_checkpoint_and_hanging_binding_options_require_a_controlled_setup():
    for argv in [['--resume-step','500'],['--resume-run','example'],
                 ['--resume-run','example','--resume-step','4000'],
                 ['--bind-hanging-nodes'],['--freeze-topology','--bind-hanging-nodes'],
                 ['--patch-normal-weight','nan'],['--face-mode','patch']]:
        with pytest.raises(SystemExit):options(argv)
    value=options(['--resume-run','example','--resume-step','500','--freeze-topology',
                   '--support-mode','surface','--bind-hanging-nodes','--face-mode','patch'])
    assert value.freeze_topology and value.bind_hanging_nodes


def test_echo_pruning_requires_explicit_evidence_and_initialization_freeze():
    for argv in [['--echo-prune'],['--echo-prune','--echo-confidence'],
                 ['--echo-prune','--echo-confidence','--freeze-topology','--support-mode','surface']]:
        with pytest.raises(SystemExit):options(argv)
    value=options(['--echo-prune','--echo-confidence','--freeze-topology','--support-mode','surface',
                   '--resume-run','example','--resume-step','500'])
    assert value.echo_prune and value.echo_confidence


def test_support_topology_contains_hits_and_stays_inside_its_bounds():
    origin=np.zeros((3,3),np.float32)
    direction=np.eye(3,dtype=np.float32)
    ranges=np.array([2,3,4],np.float32)
    center,extent,cells=supported_cells(origin,direction,ranges,4)
    hit_cells=np.floor((origin+direction*ranges[:,None]-(center-extent/2))/(extent/16)).astype(int)
    assert len(np.unique(cells,axis=0))==len(cells)
    assert (cells>=0).all() and (cells<16).all()
    assert all(any(np.array_equal(v,h) for v in cells) for h in hit_cells)


def test_geometry_probes_cover_six_axes_with_proper_rotations():
    origin=np.array([1,2,3],np.float32);poses=probe_transforms(origin)
    assert len(poses)==6
    for pose in poses:
        np.testing.assert_allclose(pose[:3,:3].T@pose[:3,:3],np.eye(3),atol=1e-6)
        np.testing.assert_allclose(np.linalg.det(pose[:3,:3]),1,atol=1e-6)
        np.testing.assert_allclose(pose[:3,3],origin)


def test_normal_consistency_mask_rejects_unsupported_and_depth_edges():
    torch=pytest.importorskip('torch')
    depth=torch.ones(7,7)*3;opacity=torch.ones_like(depth);truth=depth.clone()
    mask=geometry_mask(depth,opacity,truth)
    assert mask.sum()==25 and not mask[0].any()
    truth[3,3]=float('inf')
    assert not geometry_mask(depth,opacity,truth)[2:5,3].any()
    truth.fill_(3);depth[3,3]=3.2;truth[3,3]=3.2
    assert not geometry_mask(depth,opacity,truth)[3,3]
    depth.fill_(3);opacity[3,3]=.1
    assert not geometry_mask(depth,opacity,truth)[3,3]


@pytest.mark.parametrize('margin',[0.,.03,.3])
def test_cell_support_matches_expanded_point_boxes_without_heldout_or_nearest_k(margin):
    rng=np.random.default_rng(72);points=rng.uniform(.1,1.9,(17,3));minimum=np.zeros(3);extent=2.;level=3
    coordinates=np.array(list(np.ndindex(8,8,8)));centers=(coordinates+.5)*.25
    support=LiDARCellSupport(points,minimum,extent,margin)
    keep=support.keep(centers,np.full(len(centers),level))
    delta=abs(centers[:,None]-points[None])
    expected=(delta<.125+margin).all(2).any(1)
    np.testing.assert_array_equal(keep,expected)
    hit_cells=np.floor(points/.25).astype(int);hit_centers=(hit_cells+.5)*.25
    assert support.keep(hit_centers,np.full(len(hit_centers),level)).all()


def test_audit_excludes_training_and_development_scans_and_preserves_ray_order():
    names=('train','dev','a','b','c','d','e')
    ids=np.repeat(np.arange(7),[2,3,4,2,3,5,4])
    scans,mask,remapped=select_scan_rows(names,ids,{'train','dev'},3)
    assert [names[i] for i in scans]==['a','c','e']
    np.testing.assert_array_equal(remapped,np.repeat([0,1,2],[4,3,4]))
    assert not np.isin(ids[mask],[0,1]).any()
    with pytest.raises(ValueError):select_scan_rows(names,ids,{'train','dev'},6)


def test_loss_mask_does_not_create_artificial_depth_edges_on_a_plane():
    torch=pytest.importorskip('torch')
    class PlaneCamera:
        def depth2normal(self,depth,**kwargs):
            v,u=torch.meshgrid(torch.arange(7.),torch.arange(7.),indexing='ij')
            points=torch.stack(((u-3)*depth,(v-3)*depth,depth))
            dx=points[:,1:-1,2:]-points[:,1:-1,:-2]
            dy=points[:,2:,1:-1]-points[:,:-2,1:-1]
            result=torch.zeros_like(points)
            result[:,1:-1,1:-1]=torch.nn.functional.normalize(torch.cross(dx,dy,dim=0),dim=0)
            return result
    depth=torch.ones(3,7,7)*3
    normal=torch.zeros_like(depth);normal[2]=1
    package=dict(raw_depth=depth,raw_T=torch.zeros(1,7,7),raw_normal=normal)
    mask=torch.zeros(7,7,dtype=torch.bool);mask[1:-1,1:-1]=True;mask[3,3]=False
    loss,count=supported_normal_consistency(PlaneCamera(),package,mask)
    assert count==24 and float(loss)==0.
    broken=dict(package,raw_depth=torch.where(mask,depth,0.))
    incorrect,_=supported_normal_consistency(PlaneCamera(),broken,mask)
    assert incorrect>.05
