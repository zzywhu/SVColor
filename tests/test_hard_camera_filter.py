from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.hard_camera_filter import (GrossValidation,HardCameraFilter,RayInliers,
    endpoint_statistics,robust_cutoff,solve_gross_ba)


def evidence(count=5):
    poses=np.repeat(np.eye(4)[None],count,axis=0)
    stats=dict(groups=np.full(count,24),inlier_groups=np.full(count,24),
        inlier_ratio=np.ones(count),anchors=np.full(count,3),cost=np.full(count,.1))
    info=dict(fit_groups=np.full(count,24),neighbors=np.full(count,3),image_cells=np.full(count,8),
        translation_min=np.full(count,.03),translation_max=np.full(count,.1),translation_condition=np.full(count,.3))
    report=dict(info=info,fit={k:v.copy() for k,v in stats.items()},validation={k:v.copy() for k,v in stats.items()},
        validation_before=stats,proposal={})
    return report,poses


def test_gross_cutoff_and_group_votes_do_not_count_reused_views_as_new_points():
    cutoff,_=robust_cutoff(np.r_[np.linspace(.1,.5,100),8.,np.inf])
    assert cutoff==2.
    # One source group is seen by three targets, not three independent points.
    result=endpoint_statistics(np.array([0,0,0,0]),np.array([1,2,3,1]),np.array([7,7,7,8]),
        np.array([.2,.3,9.,8.]),cutoff,4,np.ones(4,bool))
    assert result['groups'][0]==2 and result['inlier_groups'][0]==1
    assert result['inlier_ratio'][0]==.5 and result['anchors'][0]==0


def test_hard_whitelist_excludes_sources_and_neighbors_and_requires_recovery():
    report,poses=evidence();controller=HardCameraFilter(len(poses))
    report['fit']['inlier_ratio'][2]=.3
    controller.update(report,poses,poses,poses)
    assert np.array_equal(controller.whitelist,[True,True,False,True,True])
    draws=np.array([controller.select(2) for _ in range(2000)])
    assert 2 not in draws and set(draws)=={0,1,3,4}
    assert controller.neighbor([2]) is None and controller.neighbor([2,3])==3
    clone=HardCameraFilter(len(poses),state=controller.state_dict())
    assert [controller.select(2) for _ in range(100)]==[clone.select(2) for _ in range(100)]
    report['fit']['inlier_ratio'][2]=1.
    controller.update(report,poses,poses,poses)
    assert not controller.whitelist[2]
    controller.update(report,poses,poses,poses)
    assert controller.whitelist[2]
    controller.whitelist[:]=False
    with pytest.raises(RuntimeError,match='whitelist is empty'):controller.select(0)


def validation_scene():
    poses=np.repeat(np.eye(4)[None],4,axis=0);y,x=np.mgrid[:64,:64]
    images=torch.tensor(np.stack([.2+x/100]*4),dtype=torch.float64)
    a,b,groups=[],[],[]
    for i in range(4):
        for j in range(i+1,4):
            a.extend([i]*12);b.extend([j]*12);groups.extend(i*12+np.arange(12))
    xyz=np.tile(np.array([[v/10,0,4.] for v in range(-2,3)]),(len(a),1))
    term=SimpleNamespace(images=images,xyz=torch.tensor(xyz),a=torch.tensor(np.repeat(a,5)),
        b=torch.tensor(np.repeat(b,5)),groups=np.array(groups))
    k=np.array([[50.,0,32],[0,50.,32],[0,0,1.]])
    return term,poses,k


def test_independent_guard_rejects_bad_camera_but_allows_coordinated_move():
    term,poses,k=validation_scene();guard=GrossValidation(term,poses,k,2.,np.ones(4,bool))
    assert guard.supported.all()
    bad=poses.copy();bad[0,0,3]=.3
    checked,audit=guard.filter_candidate(poses,bad,np.arange(4))
    np.testing.assert_array_equal(checked,poses)
    assert audit['rolled_back']==[0]
    coordinated=poses.copy();coordinated[:,0,3]=.1
    checked,audit=guard.filter_candidate(poses,coordinated,np.arange(4))
    np.testing.assert_array_equal(checked,coordinated)
    assert not audit['rolled_back']


def test_rgb_gross_rejection_keeps_channels_and_camera_jacobians_together():
    term=SimpleNamespace(ids=np.array([1,2,3]))
    term.evaluate=lambda p,j:(np.arange(9),np.arange(54).reshape(9,6) if j else None,
        term.ids.repeat(3) if j else None)
    filtered=RayInliers(term,np.array([True,False,True]))
    error,jac,ids=filtered.evaluate(None,True)
    np.testing.assert_array_equal(error,[0,1,2,6,7,8])
    np.testing.assert_array_equal(ids,[1,1,1,3,3,3])
    np.testing.assert_array_equal(jac[:,0],[0,6,12,36,42,48])


def test_diagnostic_coarse_pose_is_never_committed_and_lm_budget_is_preserved(monkeypatch):
    import src.hard_camera_filter as module
    calls=[];initial=np.repeat(np.eye(4)[None],4,axis=0)
    def solve(poses,reference,patch,photo,steps,**kwargs):
        calls.append((poses.copy(),steps,kwargs))
        proposal=poses.copy()
        if len(calls)==1:proposal[:,0,3]=.08
        return proposal,[dict(accepted=len(calls)==1)]
    monkeypatch.setattr(module,'solve_pose_system',solve)
    monkeypatch.setattr(module,'patch_information',lambda *args:evidence(4)[0]['info'])
    monkeypatch.setattr(module,'fit_statistics',lambda *args:evidence(4)[0]['fit'])
    class Patch:
        patch_count=21
        def evaluate(self,p,j):return np.repeat(np.r_[np.ones(20)*.1,9.],5),None,None
        def subset(self,mask):
            assert mask.sum()==20
            return SimpleNamespace(patch_count=20)
    final,history,report=solve_gross_ba(initial,initial,Patch(),None,None,np.eye(3),steps=3)
    np.testing.assert_array_equal(final,initial)
    np.testing.assert_array_equal(calls[1][0],initial)
    assert [c[1] for c in calls]==[1,2]
    assert history[0]['diagnostic_only'] and report['proposal']['fit_patch_rejected']==1
