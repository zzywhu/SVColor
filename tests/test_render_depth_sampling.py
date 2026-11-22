from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.render_depth_sampling import sample_depth_pixels
from src.shared_svraster_ba import RenderedSurface
from src.surface_patch_pose import SurfacePatchPhoto


def test_candidates_only_draw_from_finite_positive_near_depth_and_mask_empty_views():
    depth=torch.full((2,40,40),float('nan'))
    depth[0,15,18]=30.
    depth[0,15,19]=30.001
    depth[0,15,20]=float('inf')
    depth[0,15,21]=-1
    depth[0,15,22]=0
    pixels,valid,counts=sample_depth_pixels(depth,np.random.default_rng(2),50,border=10)
    assert counts.tolist()==[1,0]
    assert valid[0].all() and not valid[1].any()
    np.testing.assert_array_equal(pixels[0],np.tile([18,15],(50,1)))
    # Empty-view placeholders remain safe image indices, never valid samples.
    assert (pixels[1]==10).all()


def test_five_point_candidate_footprint_must_have_valid_depth():
    depth=torch.zeros(1,50,50)
    for dx,dy in ((0,0),(-2,0),(2,0),(0,-2),(0,2)):depth[0,25+dy,25+dx]=4
    offsets=((0,0),(-2,0),(2,0),(0,-2),(0,2))
    pixels,valid,counts=sample_depth_pixels(depth,np.random.default_rng(3),32,border=10,offsets=offsets)
    assert counts.tolist()==[1] and valid.all()
    np.testing.assert_array_equal(pixels[0],np.tile([25,25],(32,1)))
    depth[0,25,27]=31
    assert not sample_depth_pixels(depth,np.random.default_rng(3),32,border=10,offsets=offsets)[1].any()


def test_depth_masked_patch_retains_baseline_pairing_budget_and_unweighted_factors():
    poses=np.repeat(np.eye(4)[None],3,axis=0)
    gray=torch.arange(80).float()[None,None,:].expand(3,80,80)/80
    depths=torch.zeros_like(gray)
    depths[:2,28:53,28:53]=5
    depths[:,10:20,10:20]=40
    k=np.array([[80.,0,40.],[0,80.,40.],[0,0,1.]])
    patch=SurfacePatchPhoto(None,gray,poses,k,np.random.default_rng(7),centers=128,per_pair=24,
        surface_query=RenderedSurface(depths),candidate_depths=depths,pairs=[(0,1),(0,2)])
    assert patch.patch_count==24 and patch.target_patch_counts.tolist()==[0,24,0]
    assert (patch.a==0).all() and (patch.b==1).all()
    assert patch.candidate_pixel_counts[2]==0
    assert not hasattr(patch,'normalization_scale') and not hasattr(patch,'patch_weights')
    xyz=patch.xyz.numpy()
    uv=np.rint(xyz[:,:2]/xyz[:,2:]*80+40).astype(int)
    z=depths[0,uv[:,1],uv[:,0]]
    assert ((z>0)&(z<=30)&torch.isfinite(z)).all()
    residual,jac,_=patch.evaluate(poses,True)
    assert np.isfinite(jac).all() and np.max(np.abs(residual))==0
    with pytest.raises(ValueError,match='No mutually visible candidate patches'):
        SurfacePatchPhoto(None,gray,poses,k,np.random.default_rng(7),
            surface_query=RenderedSurface(torch.zeros_like(depths)),candidate_depths=torch.zeros_like(depths))


def test_sh_sampling_has_same_depth_mask_and_no_empty_view_fallback(monkeypatch):
    import src.sh_pose_photo as module
    monkeypatch.setattr(module,'ray_intervals',lambda *args:None)
    def render(field,origin,direction,intervals,background):return direction*0+.5,torch.ones(len(direction))
    gray=torch.arange(50).float()[None,None,:].expand(2,50,50)/30
    depths=torch.zeros_like(gray);depths[0,20:30,20:30]=6;depths[:,5:15,5:15]=31
    cameras=[SimpleNamespace(image=g[None].expand(3,-1,-1)) for g in gray]
    field=SimpleNamespace(keys=torch.tensor([0]),density=torch.zeros(1))
    factor=module.SHPosePhoto(field,cameras,np.repeat(np.eye(4)[None],2,axis=0),depths,gray,
        np.array([[10.,0,20.],[0,10.,20.],[0,0,1.]]),np.random.default_rng(2),.25,
        rays_per_view=48,render_fn=render,sample_rendered_depth=True)
    assert len(factor.ids)==48 and (factor.ids==0).all()
    assert factor.candidate_pixel_counts.tolist()==[100,0]
    assert ((factor.pixels>=20)&(factor.pixels<30)).all()
    assert not hasattr(factor,'normalization_scale')
