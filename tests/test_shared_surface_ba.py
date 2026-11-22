from types import SimpleNamespace

import numpy as np
from scipy.sparse import csr_matrix
import torch

from src.shared_surface_field import RaySamples,ray_moments,SharedSurfaceField
from src.shared_surface_patch import SharedSurfacePhoto,sample_images
from src.shared_surface_solver import solve_shared_surface
from src.pose_solver import left_increment


def test_first_return_conditional_mean_derivative_and_empty_rays():
    rows=torch.tensor([0,0,0,2,2])
    tau=torch.tensor([.1,.5,.2,.3,.9],dtype=torch.float64,requires_grad=True)
    distance=torch.tensor([1.,1.1,1.2,3.,3.2],dtype=torch.float64)
    mean,mass,variance,jac=ray_moments(rows,tau,distance,3)
    assert mass[1]==0 and torch.isfinite(mean).all() and (variance>=0).all()
    for ray in (0,2):
        numeric=torch.autograd.grad(mean[ray],tau,retain_graph=True)[0]
        np.testing.assert_allclose(numeric[rows==ray].detach(),jac[rows==ray].detach(),atol=1e-12)
        assert torch.all(numeric[rows!=ray]==0)


def test_shared_corner_depth_jacobian_matches_autograd():
    rng=np.random.default_rng(10)
    rows=torch.tensor([0]*4+[1]*4)
    keys=torch.arange(8).repeat(8,1)
    basis=torch.tensor(rng.dirichlet(np.ones(8),8),dtype=torch.float64)
    initial=torch.tensor(rng.normal(size=8),dtype=torch.float64)
    sample=RaySamples(rows,keys,basis,torch.linspace(1.,1.2,8,dtype=torch.float64),
        torch.full((8,),.05,dtype=torch.float64),initial,2,8.)
    sample.bind(torch.arange(8))
    values=initial.clone().requires_grad_()
    tau,dtau=sample.optical(values)
    mean,_,_,dmean=ray_moments(rows,tau,sample.distance,2)
    analytic=sample.matrix(dmean*dtau,8).toarray()
    for ray in range(2):
        numeric=torch.autograd.grad(mean[ray],values,retain_graph=True)[0]
        np.testing.assert_allclose(analytic[ray],numeric.detach(),atol=1e-12)
    assert np.count_nonzero(analytic[0])==8 and np.count_nonzero(analytic[1])==8
    total=torch.zeros(2,dtype=torch.float64).index_add(0,rows,tau)
    mass=-torch.expm1(-total)
    nll=.2*total-torch.log(mass)
    optical=sample.matrix(dtau,8)
    nll_jac=.2*optical-optical.multiply(((1-mass)/mass).detach().numpy()[:,None])
    for ray in range(2):
        numeric=torch.autograd.grad(nll[ray],values,retain_graph=True)[0]
        np.testing.assert_allclose(nll_jac.toarray()[ray],numeric.detach(),atol=1e-12)


def test_image_pose_and_world_position_jacobians():
    y,x=np.mgrid[:64,:64]
    image=torch.tensor((.5+.1*np.sin(x*.2)+.1*np.cos(y*.17))[None],dtype=torch.float64)
    k=np.array([[45.,0,32.],[0,47.,31.],[0,0,1.]])
    poses=np.eye(4)[None]
    xyz=np.array([[.13,.23,4.1],[-.32,.14,3.8]])
    camera=np.zeros(2,int);point=np.arange(2)
    result=sample_images(image,poses,xyz,k,camera,point,True)
    eps=1e-6
    for column in range(6):
        step=np.zeros(6);step[column]=eps
        plus=sample_images(image,left_increment(poses[0],step)[None],xyz,k,camera,point)['value']
        minus=sample_images(image,left_increment(poses[0],-step)[None],xyz,k,camera,point)['value']
        np.testing.assert_allclose((plus-minus)/(2*eps),result['camera_jac'][:,column],atol=1e-8)
    for column in range(3):
        step=np.zeros(3);step[column]=eps
        plus=sample_images(image,poses,xyz+step,k,camera,point)['value']
        minus=sample_images(image,poses,xyz-step,k,camera,point)['value']
        np.testing.assert_allclose((plus-minus)/(2*eps),result['world_gradient'][:,column],atol=1e-8)


def synthetic_scene():
    y,x=np.mgrid[:80,:80]
    k=np.array([[65.,0,40.],[0,65.,40.],[0,0,1.]])
    truth=np.repeat(np.eye(4)[None],3,axis=0);truth[:,0,3]=[-.3,0,.3]
    images=[]
    for pose in truth:
        world_x=(x-40)/65*4-pose[0,3];world_y=(y-40)/65*4
        images.append(.5+.14*np.sin(5*world_x)+.12*np.cos(4*world_y)+.1*np.sin(3*world_x+5*world_y))
    images=torch.tensor(np.array(images),dtype=torch.float64)
    centers=np.array([(a,b,4.) for a in np.linspace(-.6,.6,5) for b in np.linspace(-.4,.4,4)])
    offset=np.array([[0,0,0],[.08,0,0],[-.08,0,0],[0,.08,0],[0,-.08,0]])
    xyz=(centers[:,None]+offset).reshape(-1,3)
    measured=np.linalg.norm(xyz,axis=1);direction=xyz/measured[:,None]
    graph=dict(bank_ids=np.arange(20),camera=np.tile(np.arange(3),20),patch=np.repeat(np.arange(20),3))
    return images,k,truth,xyz,measured,direction,graph


def test_joint_system_updates_actual_geometry_and_relative_camera_motion():
    images,k,truth,xyz,measured,direction,graph=synthetic_scene()
    initial=truth.copy();initial[1,0,3]+=.06
    class Field:
        initial=torch.tensor([.03],dtype=torch.float64)
        directions=torch.tensor(direction,dtype=torch.float64)
        def __init__(self):self.measured=torch.tensor(measured,dtype=torch.float64)
        def evaluate(self,values,jacobian=False):
            value=float(np.asarray(values)[0]);n=len(measured)
            result=dict(xyz=direction*(measured+value)[:,None],depth=measured+value,
                        nll=np.full(n,.01+(value/.1)**2))
            if jacobian:result.update(depth_jac=csr_matrix(np.ones((n,1))),
                nll_jac=csr_matrix(np.full((n,1),2*value/.1**2)))
            return result
    field=Field();start=field.evaluate(field.initial)['xyz']
    photo=SharedSurfacePhoto(images,initial,k,graph,start,.2,np.random.default_rng(1))
    settings=SimpleNamespace(surface_density_fraction=.2,surface_range_sigma=.05,surface_nll_weight=1.)
    result,density,report=solve_shared_surface(initial,initial,field,photo,settings,steps=6)
    assert abs(density[0])<.03
    initial_difference=(initial[1,0,3]-initial[0,0,3])-(truth[1,0,3]-truth[0,0,3])
    final_difference=(result[1,0,3]-result[0,0,3])-(truth[1,0,3]-truth[0,0,3])
    assert abs(final_difference)<abs(initial_difference)
    assert any(item['accepted'] for item in report['history'])
    assert report['dimensions']>18


def test_query_appearance_uses_training_images_only():
    images,k,poses,xyz,_,_,graph=synthetic_scene()
    graph['camera']=np.tile(np.arange(3),20)
    a=SharedSurfacePhoto(images,poses,k,graph,xyz,.2,np.random.default_rng(1),template_views=[0,2])
    altered=images.clone();altered[1]=1-altered[1]
    b=SharedSurfacePhoto(altered,poses,k,graph,xyz,.2,np.random.default_rng(1),template_views=[0,2])
    np.testing.assert_array_equal(a.appearance,b.appearance)


def test_geometry_commit_updates_shared_parameter_and_only_changed_adam_entries():
    parameter=torch.nn.Parameter(torch.arange(8,dtype=torch.float64).reshape(8,1))
    state={'exp_avg':torch.ones_like(parameter),'exp_avg_sq':torch.ones_like(parameter),'step':12}
    field=SharedSurfaceField.__new__(SharedSurfaceField)
    field.model=SimpleNamespace(_geo_grid_pts=parameter,optimizer=SimpleNamespace(state={parameter:state}))
    field.active_ids=torch.tensor([1,4]);field.initial=parameter.detach().flatten()[field.active_ids].clone()
    assert field.commit([1.,4.2])==1
    assert abs(float(parameter[4])-4.2)<1e-12
    assert state['exp_avg'][4]==0 and state['exp_avg'][1]==1
    assert state['exp_avg_sq'][4]==0 and state['step']==12
