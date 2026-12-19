import numpy as np
import pytest

from src.surface_geometry_constraints import hanging_node_constraints,HangingNodeBindings,FaceCycleSampler,patch_geometry_loss
from src.progressive_geometry import shared_faces


def test_hanging_bindings_match_entire_coarse_fine_faces_and_backpropagate():
    torch=pytest.importorskip('torch')
    centers=np.array([[-.5,0.,0.]]+[[.25,y,z] for y in (-.25,.25) for z in (-.25,.25)])
    sizes=np.array([1.,.5,.5,.5,.5]);levels=np.array([1,2,2,2,2])
    bits=np.array(list(np.ndindex(2,2,2)))
    corners=centers[:,None]+(bits[None]-.5)*sizes[:,None,None]
    unique,keys=np.unique(corners.reshape(-1,3),axis=0,return_inverse=True);keys=keys.reshape(-1,8)
    def lookup(points):
        inside=(abs(points[:,None]-centers[None])<sizes[None,:,None]*.5).all(2)
        return np.where(inside.any(1),inside.argmax(1),-1)
    left,right,axis,_=shared_faces(centers,sizes,levels,lookup)
    layers=hanging_node_constraints(centers,sizes,levels,keys,left,right,axis)
    bindings=HangingNodeBindings(layers,'cpu')
    assert bindings.count==5
    density=torch.randn(len(unique),requires_grad=True);bindings.project(density)
    # Check every fine patch at49 off-grid interior positions, not just vertices.
    def value(ids,uv):
        factors=torch.where(torch.tensor(bits)[None].bool(),uv[:,None],1-uv[:,None])
        return (factors.prod(2)*density[torch.tensor(keys)[ids]]).sum(1)
    for fine in range(1,5):
        yz=np.array(list(np.ndindex(7,7)))/8+.0625
        q=np.column_stack((np.zeros(len(yz)),corners[fine,0,1:]+yz*sizes[fine]))
        a=torch.tensor((q-corners[fine,0])/sizes[fine],dtype=torch.float32)
        b=torch.tensor((q-corners[0,0])/sizes[0],dtype=torch.float32)
        torch.testing.assert_close(value(np.full(len(q),fine),a),value(np.zeros(len(q),int),b),atol=2e-6,rtol=2e-6)
    coefficients=torch.linspace(-1,1,len(density));(density*coefficients).sum().backward()
    bindings.backward(density);actual=density.grad.clone()
    independent=torch.randn(len(unique),requires_grad=True);effective=independent
    for target,parent,weight in bindings.layers:effective=effective.index_copy(0,target,(effective[parent]*weight).sum(1))
    (effective*coefficients).sum().backward()
    torch.testing.assert_close(actual,independent.grad)


def test_face_cycle_visits_every_sample_before_reuse():
    pytest.importorskip('torch')
    sampler=FaceCycleSampler(100,'cpu')
    values=np.concatenate([sampler.sample(25).numpy() for _ in range(4)])
    assert len(np.unique(values))==100


def test_patch_loss_moves_depth_toward_sheet_without_replacing_legacy_normals():
    torch=pytest.importorskip('torch')
    depth=torch.tensor([1.06,1.06],requires_grad=True)
    predicted=torch.tensor([[.6,0,.8],[.6,0,.8]],requires_grad=True)
    package=dict(depth=depth,normal=predicted,mass=torch.ones(2),strength=torch.ones(2),intersected=torch.ones(2,dtype=torch.bool))
    origins=torch.zeros(2,3);directions=torch.tensor([[0.,0,1.]]).repeat(2,1)
    points=directions.clone();weights=torch.tensor([1.,.1]);old=torch.tensor([True,False])
    metric,normal,count,ncount=patch_geometry_loss(package,origins,directions,torch.ones(2),points,directions,weights,old)
    assert count==2 and ncount==1
    (metric+normal).backward()
    assert (depth.grad>0).all() and predicted.grad[0].abs().sum()==0 and predicted.grad[1].abs().sum()>0
