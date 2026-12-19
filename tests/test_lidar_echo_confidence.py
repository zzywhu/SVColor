import numpy as np
import pytest
from src.lidar_echo_confidence import echo_confidence,confidence_prune_mask,confidence_mean


def synthetic_returns(occluded=False):
    target=np.array([0.,0.,2.]);origins=[np.zeros(3)];points=[target]
    for i in range(1,7):
        origin=np.array([.2*np.cos(i),.2*np.sin(i),0.])
        ray=target-origin;ray/=np.linalg.norm(ray)
        origins.append(origin);points.append(origin+ray*(1. if occluded else 4.))
    origins=np.array(origins);points=np.array(points);rays=points-origins;ranges=np.linalg.norm(rays,axis=1)
    return points,origins,rays/ranges[:,None],ranges,np.arange(7)


def test_isolated_return_with_independent_pass_throughs_is_downweighted():
    p,o,d,r,s=synthetic_returns()
    values,report=echo_confidence(p,o,d,r,s,p,np.zeros_like(p),np.zeros(len(p)))
    assert values['free_votes'][0]==6 and values['repeats'][0]==1
    assert values['disputed'][0] and values['weights'][0]<.05


def test_occlusion_and_missing_views_do_not_turn_a_single_hit_into_an_outlier():
    p,o,d,r,s=synthetic_returns(occluded=True)
    values,_=echo_confidence(p,o,d,r,s,p,np.zeros_like(p),np.zeros(len(p)))
    assert values['free_votes'][0]==0 and not values['disputed'][0]
    assert values['weights'][0]==pytest.approx(.65)


def test_repeated_measurements_from_one_scan_are_not_independent_support():
    p=np.array([[0,0,2.],[.001,0,2.],[.002,0,2.]])
    o=np.zeros_like(p);r=np.linalg.norm(p,axis=1);d=p/r[:,None]
    values,_=echo_confidence(p,o,d,r,np.zeros(3,int),p,np.zeros_like(p),np.zeros(3))
    assert (values['repeats']==1).all() and not values['disputed'].any()


def test_conflict_pruning_keeps_unknown_thin_hits_and_unknown_empty_cells():
    from types import SimpleNamespace
    p=np.array([[1.01,1.01,2.01],[2.01,2.01,2.01],[3.01,3.01,2.01]])
    c=np.array([[1.0625,1.0625,2.0625],[2.0625,2.0625,2.0625],[3.0625,3.0625,2.0625],[.0625,.0625,.0625],[.0625,3.0625,.0625]])
    support=SimpleNamespace(minimum=np.zeros(3),extent=4.,describe=lambda c,l:{'sheet':np.zeros(len(c),bool),'free':np.zeros(len(c),bool)})
    evidence=SimpleNamespace(free_votes=lambda q:np.where(q[:,1]<1,3,0))
    remove,report=confidence_prune_mask(p,np.array([True,False,False]),c,np.full(5,5),support,evidence)
    assert remove.tolist()==[True,False,False,True,False]
    assert report['disputed_hit_cells']==1 and report['free_empty_cells']==1


def test_confidence_weighting_reduces_outlier_influence_and_keeps_gradients():
    torch=pytest.importorskip('torch')
    residual=torch.tensor([1.,100.],requires_grad=True)
    weighted=confidence_mean(residual,torch.tensor([1.,.01]));weighted.backward()
    assert weighted<3 and residual.grad[0]>50*residual.grad[1]
