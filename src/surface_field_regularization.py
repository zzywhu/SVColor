"""Curvature-aware geometry supervision between measured LiDAR returns.

Sample inside trustworthy training-only quadratic patches and a narrow normal
tube. Penalize tangential density variation: locally the density should mainly
change along the fitted surface normal, including between original beams. The
normal profile, optical density and surface position remain learned from rays.
"""
import numpy as np


def evaluate_patch_samples(anchors,bases,coefficients,uv,offset,radius):
    """Differentiable quadratic position/tangent evaluation in metric units."""
    import torch
    u,v=uv.unbind(1);c=coefficients
    z=c[:,0]+c[:,1]*u+c[:,2]*v+c[:,3]*u*u+c[:,4]*u*v+c[:,5]*v*v
    du=c[:,1]+2*c[:,3]*u+c[:,4]*v;dv=c[:,2]+c[:,4]*u+2*c[:,5]*v
    local=torch.stack((u,v,z),dim=1)
    normal=(bases@torch.stack((-du,-dv,torch.ones_like(du)),dim=1)[...,None])[...,0]
    normal=normal/normal.norm(dim=1,keepdim=True).clamp_min(1e-8)
    points=anchors+radius*(bases@local[...,None])[...,0]+offset[:,None]*normal
    return points,normal


def tangential_density_loss(density,keys,minimum,size,leaves,points,normals,weights):
    """Remove tangential gradients without rewarding larger normal gradients.

    The normalization is detached: loss cannot decrease by just increasing the
    normal-gradient magnitude. There is no imposed SDF value or gradient norm.
    """
    import torch
    leaves=leaves.long();inside=leaves>=0;leaves=leaves.clamp_min(0)
    uv=((points-minimum[leaves])/size[leaves]).clamp(0,1)
    basis=torch.stack((1-uv,uv),dim=-1);corners=density.flatten()[keys[leaves].long()]
    components=[]
    for axis in range(3):
        factors=list(basis.unbind(1));factors[axis]=uv.new_tensor([-1.,1.]).expand(len(uv),2)
        x,y,z=factors
        components.append((corners*(x[:,:,None,None]*y[:,None,:,None]*z[:,None,None,:]).flatten(1)).sum(1))
    gradient=torch.stack(components,dim=1)/size[leaves]
    magnitude2=gradient.square().sum(1)
    valid=(inside&(magnitude2>.05**2)&(weights>.1)).detach()
    tangent=gradient-(gradient*normals).sum(1)[:,None]*normals
    error=tangent.square().sum(1)/magnitude2.detach().clamp_min(.05**2)
    weight=weights*valid
    loss=(error*weight).sum()/weight.sum().clamp_min(1e-8)
    return loss,int(valid.sum()),int(inside.sum())


class SurfaceFieldSamples:
    """Uniform spatial patch visits, independent of the measurement-ray RNG."""
    def __init__(self,patches,device,*,radius=.06,tube=.03):
        import torch
        from src.lidar_geometry import EpochRaySampler
        valid=np.asarray(patches['confidence'])>.1
        if not valid.any():raise ValueError('No trustworthy training MLS patches')
        self.anchors,self.bases,self.coefficients,self.weights=[torch.as_tensor(patches[k][valid],device=device,dtype=torch.float32)
            for k in ('anchors','bases','coefficients','confidence')]
        self.fit_radius=float(patches['radius']);self.radius=min(radius,.4*self.fit_radius);self.tube=tube
        self.sampler=EpochRaySampler(len(self.anchors),seed=7291,device=device)
        self.generator=torch.Generator(device=device).manual_seed(7292)

    def sample(self,batch):
        import torch
        ids=self.sampler.sample(batch)
        random=torch.rand((len(ids),3),device=self.anchors.device,generator=self.generator)
        angle=2*np.pi*random[:,0];r=self.radius/self.fit_radius*random[:,1].sqrt()
        uv=torch.stack((angle.cos()*r,angle.sin()*r),dim=1)
        # Rotate through three strata to visit both sides and the surface.
        stratum=torch.arange(len(ids),device=ids.device)%3-1
        offset=stratum*self.tube
        points,normal=evaluate_patch_samples(self.anchors[ids],self.bases[ids],self.coefficients[ids],uv,offset,self.fit_radius)
        return points,normal,self.weights[ids]


def scheduled_density_lr(initial,final_scale,step,start,end):
    progress=min(1.,max(0.,(step-start)/max(1,end-start)))
    return initial*final_scale**progress
