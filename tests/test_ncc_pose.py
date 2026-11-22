import numpy as np
import pytest
import torch

from src.ncc_pose_photo import make_pose_patch,ncc_residual
from src.pose_solver import left_increment,solve_pose_system
from src.surface_patch_pose import SurfacePatchPhoto


def scene(flat=False):
    y,x=np.mgrid[:80,:96]
    k=np.array([[75.,0,47.5],[0,75.,39.5],[0,0,1.]])
    poses=np.repeat(np.eye(4)[None],2,axis=0);poses[:,0,3]=[-.15,.15]
    images=[]
    for i,pose in enumerate(poses):
        a=(x-k[0,2])/k[0,0]*4-pose[0,3];b=(y-k[1,2])/k[1,1]*4
        value=np.full(x.shape,.5) if flat else .5+.12*np.sin(6*a)+.1*np.cos(5*b)+.1*np.sin(4*a+3*b)
        images.append(value if i==0 else .75*value+.12)
    images=torch.tensor(np.array(images),dtype=torch.float64)
    def query(c2w,ids,uv,intrinsics):
        shape=uv.shape[:-1];ids=np.broadcast_to(ids,shape)
        local=np.concatenate(((uv-intrinsics[:2,2])/intrinsics.diagonal()[:2],np.ones((*shape,1))),axis=-1)
        ray=np.einsum('...ij,...j->...i',c2w[ids,:3,:3],local)
        origin=c2w[ids,:3,3];distance=(4-origin[...,2])/ray[...,2]
        xyz=origin+distance[...,None]*ray
        valid=(uv[...,0]>=1)&(uv[...,0]<95)&(uv[...,1]>=1)&(uv[...,1]<79)
        return xyz,np.linalg.norm(xyz-origin,axis=-1),valid
    normal=lambda ids,xyz:np.broadcast_to([0.,0.,1.],xyz.shape).copy()
    return images,poses,k,query,normal


def patch(poses=None):
    images,truth,k,query,normal=scene()
    return make_pose_patch(None,images,truth if poses is None else poses,k,np.random.default_rng(11),
        centers=24,per_pair=16,surface_query=query,metric='ncc',normal_query=normal)


def test_squared_ncc_residual_jacobian_matches_autograd_and_brightness_invariance():
    rng=np.random.default_rng(11)
    a,b=rng.uniform(.1,.8,(2,4,49))
    r,ja,jb=ncc_residual(a,b,jacobian=True)
    aa=torch.tensor(a,requires_grad=True);bb=torch.tensor(b,requires_grad=True)
    ac=aa-aa.mean(1,keepdim=True);bc=bb-bb.mean(1,keepdim=True)
    q=(ac*bc).sum(1).square()/((ac*ac).sum(1)*(bc*bc).sum(1)+1e-10)
    expected=torch.sqrt(1-q+1e-6)/.2
    ga,gb=torch.autograd.grad(expected.sum(),(aa,bb))
    np.testing.assert_allclose(r,expected.detach(),atol=1e-12)
    np.testing.assert_allclose(ja,ga,atol=1e-12)
    np.testing.assert_allclose(jb,gb,atol=1e-12)
    np.testing.assert_allclose(ncc_residual(a,a)[0],ncc_residual(a,.7*a+.1)[0],atol=1e-6)


def test_planar_ncc_analytic_jacobian_for_both_camera_poses():
    factor=patch();_,poses,_,_,_=scene()
    for i in range(2):
        step=np.array([.001,-.0015,.0004,.011+.005*i,.013,.002])
        poses[i]=left_increment(poses[i],step)
    _,jac,columns=factor.evaluate(poses,True)
    eps=1e-6
    for camera in range(2):
        for axis in range(6):
            d=np.zeros(6);d[axis]=eps
            plus,minus=poses.copy(),poses.copy()
            plus[camera]=left_increment(poses[camera],d);minus[camera]=left_increment(poses[camera],-d)
            numeric=(factor.evaluate(plus,False)[0]-factor.evaluate(minus,False)[0])/(2*eps)
            index=camera*6+axis
            expected=(jac*(columns==index)).sum(1)
            np.testing.assert_allclose(numeric,expected,atol=2e-5,rtol=1e-4)


def test_ncc_pose_recovery_with_exposure_difference_and_frozen_anchor():
    _,truth,_,_,_=scene();initial=truth.copy();initial[1,0,3]+=.06
    factor=patch(initial)
    final,history=solve_pose_system(initial,initial,factor,None,8,movable_cameras=[1])
    np.testing.assert_array_equal(final[0],initial[0])
    assert abs(final[1,0,3]-truth[1,0,3])<.02
    assert any(row['accepted'] for row in history)


def test_gray_factory_preserves_baseline_samples_and_residuals():
    images,poses,k,query,_=scene()
    opts=dict(centers=24,per_pair=16,surface_query=query)
    a=SurfacePatchPhoto(None,images,poses,k,np.random.default_rng(3),**opts)
    b=make_pose_patch(None,images,poses,k,np.random.default_rng(3),metric='gray',**opts)
    for x,y in zip(a.evaluate(poses,True),b.evaluate(poses,True)):np.testing.assert_array_equal(x,y)


def test_flat_patch_has_no_ncc_signal():
    a=np.ones((3,49))*.5
    r,ja,jb=ncc_residual(a,a,jacobian=True)
    assert np.isfinite(r).all() and not ja.any() and not jb.any()
