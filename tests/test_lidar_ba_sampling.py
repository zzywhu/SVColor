from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.lidar_ba_sampling import (LiDARSupportAtlas,LiDARSupportBank,LiDARSupportedSurface,
    stratified_indices,return_reliability)


def atlas(radius=.3,occluded=False):
    x,y=np.meshgrid(np.linspace(-.3,.3,15),np.linspace(-.3,.3,15))
    cloud=np.column_stack((x.ravel(),y.ravel(),np.full(x.size,4.))).astype(np.float32)
    if occluded:cloud=np.r_[cloud,[[0,0,2.]]].astype(np.float32)
    bank=SimpleNamespace(points=np.array([[0.,0.,4.]],np.float32),normals=np.array([[0.,0.,-1.]],np.float32),
        radius=np.array([radius],np.float32),occluders=cloud,config=LiDARSupportBank.config)
    poses=np.eye(4)[None];k=np.array([[80.,0,40.],[0,80.,40.],[0,0,1.]])
    return LiDARSupportAtlas(bank,poses,k,(80,80),'cpu'),poses,k


def test_support_requires_finite_lidar_footprint_and_independent_visibility():
    a,poses,k=atlas();uv=np.array([[[40.2,40.3],[60.,40.]]])
    xyz,distance,good=a.query(poses,np.array([[0]]),uv,k)
    assert good.tolist()==[[True,False]]
    np.testing.assert_allclose(xyz[0,0],[.01,.015,4],atol=2e-6)
    assert distance[0,0]>4
    hidden,_,_=atlas(occluded=True)
    assert not hidden.query(poses,np.array([[0]]),uv[:,:1],k)[2].any()
    tiny,_,_=atlas(radius=.03)
    # The center ray intersects, but the bilinear footprint leaves the patch.
    assert not tiny.query(poses,np.array([[0]]),np.array([[[40.,40.]]]),k)[2].any()


def test_render_surface_is_retained_and_return_mass_is_a_separate_test():
    a,poses,k=atlas();depth=torch.full((1,80,80),4.08)
    field=SimpleNamespace(keys=torch.tensor([0]),size=torch.tensor([[.1]]))
    field.lookup=lambda x:torch.zeros(len(x),dtype=torch.long)
    probability=[.6]
    bands=[]
    def integrate(o,d,r,b,surface):
        bands.append(b)
        return dict(hit_supported=torch.ones(len(o),dtype=torch.bool),nll=torch.full((len(o),),-np.log(probability[0])))
    field.integrate=integrate
    surface=LiDARSupportedSurface(a,depth,field);uv=np.array([[[40.,40.]]]);ids=np.array([[0]])
    xyz,_,good=surface(poses,ids,uv,k)
    assert good.all();np.testing.assert_allclose(xyz[0,0,2],4.08,atol=1e-5)
    q=surface.return_probability(poses,ids,uv,k,good)
    np.testing.assert_allclose(q,.6,atol=1e-6)
    np.testing.assert_allclose(return_reliability(q),.8,atol=1e-6)
    probability[0]=.8
    field.size.fill_(.001)
    np.testing.assert_allclose(surface.return_probability(poses,ids,uv,k,good),.8,atol=1e-6)
    assert bands==[.15,.15]  # Refinement cannot silently tighten the band.
    assert not surface.return_probability(poses,ids,uv,k,np.zeros_like(good)).any()
    assert surface(poses,ids,uv,k)[2].all()  # q changes do not delete geometry support.


def test_soft_return_weights_have_no_threshold_cliff_or_double_endpoint_attenuation():
    q=np.array([0.,.2,.6999,.7001,1.,np.nan])
    weight=return_reliability(q)
    assert np.isfinite(weight).all() and (weight>=.5).all() and (weight<=1).all()
    assert abs(weight[2]-weight[3])<.001 and weight[0]==.5
    # A pair combines raw probabilities once; the floor is not multiplied twice.
    pair=return_reliability(np.sqrt(np.array([0.,.25])*np.array([0.,1.])))
    np.testing.assert_allclose(pair,[.5,.75])


def test_sh_reliability_follows_opacity_filter_and_per_camera_cap(monkeypatch):
    import src.sh_pose_photo as module
    monkeypatch.setattr(module,'ray_intervals',lambda *args:(None,None,None))
    def render(field,origin,direction,intervals,background):
        return direction*0+.5,torch.where(direction[:,0]>=0,.99,.5)
    gray=torch.arange(50).float()[None,None,:].expand(2,50,50)/30
    cameras=[SimpleNamespace(image=g[None].expand(3,-1,-1)) for g in gray]
    field=SimpleNamespace(keys=torch.tensor([0]),density=torch.zeros(1))
    poses=np.repeat(np.eye(4)[None],2,axis=0)
    k=np.array([[10.,0,20.],[0,10.,20.],[0,0,1.]])
    factor=module.SHPosePhoto(field,cameras,poses,torch.ones_like(gray),gray,k,
        np.random.default_rng(1),.25,rays_per_view=1,render_fn=render,
        pixel_candidates=[np.array([[10,20],[20,20],[30,20]])]*2,
        pixel_weights=[np.array([.5,.6,.9]),np.array([.7,.8,1.])])
    np.testing.assert_array_equal(factor.ids,[0,1])
    np.testing.assert_array_equal(factor.pixels,[[20,20],[20,20]])
    np.testing.assert_allclose(factor.ray_weights,[.6,.8])
    np.testing.assert_allclose(factor.normalization_scale,np.repeat(np.sqrt([.6,.8]),3))


def test_stratification_spreads_pixels_over_image_depth_and_gradient_directions():
    rng=np.random.default_rng(4);uv=rng.uniform(5,595,(1000,2));depth=np.tile([2.,8.,16.,20.],250)
    angle=np.tile([0.,.8,1.6,2.4],250);gradient=np.column_stack((np.cos(angle),np.sin(angle)))
    valid=np.ones(1000,bool);valid[:50]=False
    chosen=stratified_indices(uv,depth,gradient,valid,rng,128,(600,600))
    assert len(chosen)==128 and len(np.unique(chosen))==128 and valid[chosen].all()
    cells=np.floor(uv[chosen]/100).astype(int)
    assert len(np.unique(cells,axis=0))==36
    counts=np.bincount(np.searchsorted([5.,12.],depth[chosen]))
    assert counts.min()>=25


def test_surface_bank_rejects_unconfirmed_single_scan_geometry():
    x,y=np.meshgrid(np.linspace(-.6,.6,35),np.linspace(-.6,.6,35))
    points=np.column_stack((x.ravel(),y.ravel(),np.full(x.size,4.))).astype(np.float32)
    cloud=np.r_[points,points+[0,0,.001]].astype(np.float32)
    distance=np.linalg.norm(cloud,axis=1)
    rays=SimpleNamespace(origins=np.zeros_like(cloud),directions=cloud/distance[:,None],ranges=distance,
        ray_scan_ids=np.repeat([0,1],len(points)))
    bank=LiDARSupportBank(rays)
    assert len(bank.points)>32 and (bank.radius<=.12).all()
    rays.ray_scan_ids[:]=0
    with pytest.raises(ValueError,match='Insufficient reliable'):LiDARSupportBank(rays)


def test_direct_candidate_pool_is_unique_and_never_backfills_unsupported_observations():
    a,poses,k=atlas();depth=torch.full((1,80,80),4.)
    y,x=np.mgrid[:80,:80];images=torch.tensor((.5+.2*np.sin(x/3)+.1*np.cos(y/3))[None],dtype=torch.float32)
    surface=LiDARSupportedSurface(a,depth,None);rng=np.random.default_rng(8)
    uv=surface.candidates(images,rng,16)
    pool=uv[0,surface.candidate_valid[0]]
    assert 0<len(pool)<len(uv[0]) and len(pool)==len(np.unique(pool,axis=0))
    contrast=np.ones(uv.shape[:2]);gradient=np.ones((*uv.shape[:2],2))
    order=surface.select(poses,uv,contrast,gradient,k,rng,16)
    assert order.shape==(1,16)
    chosen=uv[0,order[0,surface.selected_valid[0]]]
    assert len(chosen)==len(np.unique(chosen,axis=0))
    surface.atlas.indices.fill_(-1)
    uv=surface.candidates(images,rng,16);surface.select(poses,uv,contrast,gradient,k,rng,16)
    assert not surface.selected_valid.any()


def test_per_ray_hit_bands_match_individual_scalar_band_integrals(monkeypatch):
    import src.lidar_geometry as module
    field=object.__new__(module.GeometryRayField)
    field.signature=1;field.model=SimpleNamespace(signature=1,_geo_grid_pts=torch.ones(16,requires_grad=True))
    field.keys=torch.arange(16).reshape(2,8);field.minimum=torch.zeros(2,3)
    field.size=torch.full((2,1),3.);field.near=.02;field.samples=3
    def trace(f,o,d):
        n=len(o)
        return torch.arange(n+1),torch.arange(n),torch.full((n,),.5),torch.full((n,),2.5)
    monkeypatch.setattr(module,'trace_cuda',trace)
    o=torch.zeros(2,3);d=torch.tensor([[0.,0.,1.],[0.,0.,1.]]);r=torch.full((2,),1.5)
    value=field.integrate(o,d,r,torch.tensor([.1,.3]),surface=False)['nll']
    for i,band in enumerate([.1,.3]):
        scalar=field.integrate(o[:1],d[:1],r[:1],band,surface=False)['nll'][0]
        torch.testing.assert_close(value[i],scalar)
    value.sum().backward();assert torch.isfinite(field.model._geo_grid_pts.grad).all()
