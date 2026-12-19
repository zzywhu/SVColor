import numpy as np
import pytest
from src.reprojection_metrics import masked_ssim


def test_ssim_uses_only_complete_common_valid_windows():
    rng=np.random.default_rng(42);image=rng.integers(0,256,(100,100,3),dtype=np.uint8)
    mask=np.zeros((100,100),bool);mask[15:85,15:85]=True
    altered=image.copy();altered[~mask]=255-altered[~mask]
    score,count=masked_ssim(image,altered,mask)
    assert count==60*60 and score==pytest.approx(1.)
    altered[30:70,30:70]=0
    score,_=masked_ssim(image,altered,mask)
    assert score<.9


def test_ssim_reports_insufficient_mask_without_inventing_a_score():
    image=np.zeros((32,32,3),np.uint8);mask=np.zeros((32,32),bool);mask[10:15,10:15]=True
    score,count=masked_ssim(image,image,mask)
    assert score is None and count==0


def test_full_image_scores_count_black_holes_and_keep_perfect_identity_finite():
    from src.reprojection_metrics import full_image_scores,full_reprojection_row
    image=np.full((32,32,3),128,np.uint8)
    prediction=image.copy();prediction[:16]=0
    p,s=full_image_scores(image,prediction)
    assert p==pytest.approx(-10*np.log10(.5*(128/255)**2))
    assert s<.9
    assert full_image_scores(image,image)==pytest.approx((100.,1.))
    mask=np.ones((32,32),bool);mask[:16]=False
    row=full_reprojection_row(0,image,['test'],[prediction],[mask])
    assert row['test_coverage']==.5
    assert row['test_psnr_full_db']==pytest.approx(p)
    assert 'test_psnr_common_db' not in row


def test_full_ssim_includes_boundary_and_uses_rgb_channels():
    from src.reprojection_metrics import full_image_scores
    image=np.full((32,32,3),128,np.uint8)
    changed=image.copy();changed[:3,:,0]=0
    _,score=full_image_scores(image,changed)
    assert score<1
    # Reordering BGR/RGB simultaneously must not change either metric.
    np.testing.assert_allclose(full_image_scores(image[...,::-1],changed[...,::-1]),full_image_scores(image,changed))
    with pytest.raises(ValueError):full_image_scores(image.astype(float)/255,changed)


def test_full_ssim_matches_independent_reflect_padded_torch_formula():
    import torch
    import torch.nn.functional as functional
    from src.reprojection_metrics import full_image_scores
    rng=np.random.default_rng(1942)
    a=rng.integers(0,256,(24,25,3),dtype=np.uint8)
    b=rng.integers(0,256,(24,25,3),dtype=np.uint8)
    axis=torch.arange(-5,6,dtype=torch.float64)
    weights=torch.exp(-axis.square()/(2*1.5**2));weights/=weights.sum()
    kernel=(weights[:,None]*weights[None,:])[None,None].expand(3,1,11,11)
    def tensor(image):return torch.tensor(image.transpose(2,0,1)[None].copy(),dtype=torch.float64)/255
    def blur(image):return functional.conv2d(functional.pad(image,(5,5,5,5),mode='reflect'),kernel,groups=3)
    x,y=tensor(a),tensor(b);mx,my=blur(x),blur(y)
    vx,vy=blur(x*x)-mx*mx,blur(y*y)-my*my;cov=blur(x*y)-mx*my
    expected=(((2*mx*my+.01**2)*(2*cov+.03**2))/((mx*mx+my*my+.01**2)*(vx+vy+.03**2))).mean().item()
    assert full_image_scores(a,b)[1]==pytest.approx(expected,abs=1e-11)


def test_masked_reprojection_restores_shared_psnr_and_complete_ssim_windows():
    from src.reprojection_metrics import masked_reprojection_row
    gt=np.full((100,100,3),128,np.uint8)
    common=np.zeros((100,100),bool);common[15:85,15:85]=True
    prediction=gt.copy();prediction[~common]=0
    row=masked_reprojection_row(0,gt,['a','b'],[prediction,prediction],
        [common,np.ones_like(common)])
    assert row['common_pixels']==4900 and row['ssim_common_pixels']==3600
    assert row['a_psnr_common_db']==row['b_psnr_common_db']
    assert row['a_psnr_common_db']>100
    assert row['a_ssim_common']==pytest.approx(1.)
    assert row['b_psnr_own_db']<15
    assert not any('psnr_full' in key for key in row)


def test_reprojection_keeps_intermediate_snapshot_for_adaptive_refinement(tmp_path, monkeypatch):
    import json
    import sys
    from types import SimpleNamespace
    from src import colored_cloud, corner_panels, rig_reprojection
    from src.corner_schedule import schedule

    plan = schedule()
    (tmp_path / "hook.json").write_text(json.dumps(dict(plan, sequence="room0")))
    (tmp_path / "results").mkdir()
    poses = np.repeat(np.eye(4)[None], 2, axis=0)
    ids = np.array([1])
    np.savez(tmp_path / "rig.npz", poses=poses, color_train_ids=ids)
    meta = dict(frames=[{}, {}], image_size=[16, 16])
    monkeypatch.setattr(rig_reprojection, "protocols", lambda _: (
        meta, ids, {"original": poses, "corner_ba": poses}
    ))
    included = []
    monkeypatch.setattr(rig_reprojection, "add_stage_clouds",
                        lambda root, **kw: included.append(kw["include_corner"]))
    monkeypatch.setattr(colored_cloud, "CloudRenderer", lambda *args: None)
    monkeypatch.setattr(corner_panels.ReprojectionPanels, "save", lambda *args: None)
    monkeypatch.setitem(sys.modules, "src.shared_svraster_eval", SimpleNamespace(
        score_clouds=lambda renderer, folder, meta, tables, test, **kw: set(tables)
    ))
    keys = rig_reprojection.score_stages(tmp_path)
    assert included == [True]
    assert keys == {"original", "lidar", "field", "corner_ba"}
