import pytest

torch=pytest.importorskip('torch')
from src.pure_geometry_regularizers import ray_distortion,density_tv


def test_distortion_matches_pairwise_equation_without_coupling_separate_rays():
    weight=torch.tensor([.2,.3,.5,.4,.6],requires_grad=True)
    distance=torch.tensor([1.,2.,4.,10.,10.5])
    package=dict(distribution=dict(weight=weight,distance=distance,interval=torch.full((5,),.1),
        rows=torch.tensor([0,0,0,1,1]),offsets=torch.tensor([0,3,5])),
        intersected=torch.ones(2,dtype=torch.bool),mass=torch.ones(2),depth=torch.tensor([2.,10.]))
    loss,count=ray_distortion(package,package['depth'])
    expected=[]
    for sl in (slice(0,3),slice(3,5)):
        w,t=weight[sl],distance[sl]
        expected.append((w[:,None]*w[None,:]*(t[:,None]-t[None,:]).abs()).sum()+w.square().sum()*.1/3)
    torch.testing.assert_close(loss,torch.stack(expected).mean())
    assert count==2
    loss.backward();assert weight.grad.abs().sum()>0 and torch.isfinite(weight.grad).all()
    package['distribution']['distance']=distance+torch.tensor([0.,0.,0.,100.,100.])
    shifted,_=ray_distortion(package,package['depth'])
    torch.testing.assert_close(shifted,loss)
    package['mass'].zero_();empty,n=ray_distortion(package,package['depth'])
    assert n==0 and empty==0


def test_density_tv_leaves_a_constant_field_unchanged_and_reduces_a_step():
    keys=torch.arange(8).reshape(1,8)
    density=torch.ones(8,requires_grad=True)
    value,mean=density_tv(density,keys);value.backward()
    assert value==0 and mean==0 and density.grad.count_nonzero()==0
    step=torch.tensor([0.,0.,0.,0.,1.,1.,1.,1.],requires_grad=True)
    loss,_=density_tv(step,keys);assert loss==4
    loss.backward()
    torch.testing.assert_close(step.grad,torch.tensor([-1.,-1.,-1.,-1.,1.,1.,1.,1.]))
