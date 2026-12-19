import numpy as np
import pytest

from src.progressive_geometry import ResolutionSurfaceSupport,shared_faces,balance_selection,interface_loss


def test_adaptive_support_fills_small_surface_gaps_but_rejects_observed_free_space():
    x,y=np.meshgrid(np.arange(-.16,.17,.08),np.arange(-.16,.17,.08))
    points=np.column_stack((x.ravel(),y.ravel(),np.ones(x.size)))
    origins=points.copy();origins[:,2]=0
    normal=np.zeros_like(points);normal[:,2]=1
    support=ResolutionSurfaceSupport(points,origins,np.arange(len(points))%4,normal,np.ones(len(points)),[-1,-1,0],2.)
    query=np.array([[.04,.04,1.005],[.04,.04,.7]])
    assert support.keep(query,np.full(2,6)).tolist()==[True,False]
    assert support.last_report['supported_empty_cells']==1
    points=np.array([[-.005,-.005,1.],[-.005,.005,1.],[.005,-.005,1.],[.005,.005,1.]])
    origins=points.copy();origins[:,2]=0
    normal=np.zeros_like(points);normal[:,0]=1
    support=ResolutionSurfaceSupport(points,origins,np.arange(4),normal,np.ones(4),[-1,-1,0],2.)
    query=np.array([[0.,0.,.93]])
    data=support.describe(query,[6])
    assert data['sheet'][0] and data['free'][0]
    assert not support.keep(query,[6])[0]
    assert support.last_report['free_space_rejected']==1


def test_face_pairs_cover_all_four_coarse_fine_subfaces_and_preserve_balance():
    centers=np.array([[-.5,0.,0.]]+[[.25,y,z] for y in (-.25,.25) for z in (-.25,.25)])
    sizes=np.array([1.,.5,.5,.5,.5]);levels=np.array([1,2,2,2,2])
    def lookup(points):
        inside=(abs(points[:,None]-centers[None])<sizes[None,:,None]*.5).all(2)
        return np.where(inside.any(1),inside.argmax(1),-1)
    left,right,axis,point=shared_faces(centers,sizes,levels,lookup)
    seam=axis==0
    assert seam.sum()==4 and (right[seam]==0).all()
    np.testing.assert_allclose(point[seam,0],0.)
    selected=np.array([False,True,True,True,True])
    balanced=balance_selection(selected,left,right,levels)
    assert not balanced.any()
    balanced=balance_selection(np.ones(5,bool),left,right,levels)
    assert balanced.all()


def test_shared_face_normal_loss_has_gradients_on_both_cells_without_smoothing_values():
    torch=pytest.importorskip('torch')
    minimum=torch.tensor([[-1.,-.5,-.5],[0.,-.5,-.5]])
    size=torch.ones(2,1);keys=torch.arange(16).reshape(2,8)
    local=torch.tensor(list(np.ndindex(2,2,2)),dtype=torch.float32)
    xyz=minimum[:,None]+local[None]
    value=xyz[:,:,2]+torch.tensor([.2,-.2])[:,None]*xyz[:,:,0]
    density=value.flatten().requires_grad_();point=torch.tensor([[0.,0.,0.]])
    seam,normal,count=interface_loss(density,keys,minimum,size,torch.tensor([0]),torch.tensor([1]),point,torch.ones(1))
    assert seam<1e-8 and normal>.05 and count==1
    (seam+normal).backward()
    assert density.grad[:8].abs().sum()>0 and density.grad[8:].abs().sum()>0
    assert torch.isfinite(density.grad).all()
