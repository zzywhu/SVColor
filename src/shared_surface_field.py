"""Fixed LiDAR reference rays with live sparse-voxel surface derivatives.

No SDF threshold or independently movable 3-D landmarks are introduced. A
single-peak conditional first-return mean defines each surface sample inside
its measured range band. All derivatives below are analytic.
"""
import numpy as np
from scipy.sparse import coo_matrix
import torch

from src.density_activation import exp_linear_11


def ray_moments(rows, tau, distance, count):
    """Segmented first-return moments and derivative of mean w.r.t. tau."""
    tau, distance = tau.double(), distance.double()
    offsets = torch.cat((rows.new_zeros(1),torch.bincount(rows,minlength=count).cumsum(0)))
    prefix = torch.cat((tau.new_zeros(1),tau.cumsum(0)))
    total = prefix[offsets[1:]]-prefix[offsets[:-1]]
    before = prefix[:-1]-prefix[offsets[rows]]
    weight = torch.exp(-before)*-torch.expm1(-tau)
    mass = -torch.expm1(-total)
    numerator = tau.new_zeros(count).index_add(0,rows,weight*distance)
    mean = numerator/mass.clamp_min(1e-12)
    second = tau.new_zeros(count).index_add(0,rows,weight*distance.square())/mass.clamp_min(1e-12)
    cumulative = torch.cat((tau.new_zeros(1),(weight*distance).cumsum(0)))
    after_numerator = numerator[rows]-(cumulative[1:]-cumulative[offsets[rows]])
    derivative = (distance*torch.exp(-before-tau)-after_numerator-
                  mean[rows]*torch.exp(-total[rows]))/mass[rows].clamp_min(1e-12)
    return mean, mass, (second-mean.square()).clamp_min(0), derivative


class RaySamples:
    def __init__(self, rows, keys, basis, distance, length, values, count, optical_scale):
        self.rows,self.keys,self.basis = rows,keys,basis
        self.distance,self.length = distance,length
        self.frozen = values[keys].clone()
        self.count,self.optical_scale = count,optical_scale

    def bind(self, active):
        index = torch.searchsorted(active,self.keys)
        valid = (index<len(active)) & (active[index.clamp_max(len(active)-1)]==self.keys)
        self.local = torch.where(valid,index,-1)

    def subset(self, keep):
        from copy import copy
        result = copy(self)
        for name in ('rows','keys','basis','distance','length','frozen','local'):
            setattr(result,name,getattr(self,name)[keep])
        return result

    def optical(self, values):
        corners = torch.where(self.local>=0,values[self.local.clamp_min(0)],self.frozen)
        raw = (corners*self.basis).sum(1)
        sigma = exp_linear_11(raw)
        tau = sigma*self.length*self.optical_scale
        derivative = torch.where(raw>1.1,torch.ones_like(raw),sigma*.909090909091)
        return tau,derivative*self.length*self.optical_scale

    def matrix(self, coefficient, variables):
        values = (coefficient[:,None]*self.basis).detach().cpu().numpy().ravel()
        columns = self.local.detach().cpu().numpy().ravel()
        rows = self.rows.detach().cpu().numpy().repeat(8)
        valid = columns>=0
        return coo_matrix((values[valid],(rows[valid],columns[valid])),
                          shape=(self.count,variables)).tocsr()


def clipped_samples(field, origins, directions, measured, band, samples=4):
    """Return near-band and preceding-free-space quadrature on fixed rays."""
    from src.corner_scene import trace_cuda
    from src.lidar_ray_loss import trilinear_weights
    offsets,leaves,start,stop = trace_cuda(field,origins.double(),directions.double())
    rows = torch.arange(len(origins),device=origins.device).repeat_interleave(offsets.diff(),output_size=len(leaves))
    leaves = leaves.long()
    start,stop = start.clamp_min(field.near),stop.clamp_max(field.far)
    minimum = field.minimum[leaves]
    size = field.size[leaves].reshape(-1,1)
    values = field.model._geo_grid_pts.detach().flatten()
    from svraster_cuda.meta import STEP_SZ_SCALE
    def build(a,b):
        good = b-a>1e-7
        r,l = rows[good],leaves[good]
        a,b = a[good],b[good]
        fractions = (torch.arange(samples,device=a.device,dtype=a.dtype)+.5)/samples
        t = a[:,None]+(b-a)[:,None]*fractions
        xyz = origins[r,None]+t[...,None]*directions[r,None]
        basis = trilinear_weights((xyz-minimum[good,None])/size[good,None]).reshape(-1,8)
        keys = field.keys[l,None,:].expand(-1,samples,-1).reshape(-1,8)
        return RaySamples(r.repeat_interleave(samples),keys,basis,t.flatten(),
            ((b-a)/samples).repeat_interleave(samples),values,len(origins),STEP_SZ_SCALE)
    split = measured[rows]-band
    hit = build(torch.maximum(start,split),torch.minimum(stop,measured[rows]+band))
    free = build(start,torch.minimum(stop,split))
    return hit,free


class SharedSurfaceField:
    def __init__(self, field, origins, directions, measured, fit_rays, band=.15):
        self.model = field.model
        self.signature = field.signature
        self.origins,self.directions,self.measured = origins,directions,measured
        self.hit,self.free = clipped_samples(field,origins,directions,measured,band)
        fit = torch.as_tensor(fit_rays,dtype=torch.bool,device=origins.device)
        self.active_ids = self.hit.keys[fit[self.hit.rows]].unique(sorted=True)
        if not len(self.active_ids):
            raise ValueError('No LiDAR-supported surface vertices')
        self.initial = self.model._geo_grid_pts.detach().flatten()[self.active_ids].clone()
        self.hit.bind(self.active_ids); self.free.bind(self.active_ids)
        tau,_ = self.free.optical(self.initial)
        keep = (self.free.local>=0).any(1)
        self.free_constant = tau.new_zeros(len(origins)).index_add(0,self.free.rows[~keep],tau[~keep])
        self.free = self.free.subset(keep)

    def evaluate(self, values, jacobian=False):
        if self.signature!=self.model.signature:
            raise RuntimeError('Refresh shared surface associations after voxel adaptation')
        values = torch.as_tensor(values,device=self.initial.device,dtype=self.initial.dtype)
        tau,derivative = self.hit.optical(values)
        depth,mass,variance,dmean = ray_moments(self.hit.rows,tau,self.hit.distance,len(self.origins))
        free,dfree = self.free.optical(values)
        free_total = self.free_constant.double()+free.new_zeros(len(self.origins),dtype=torch.float64).index_add(0,self.free.rows,free.double())
        nll = free_total-torch.log(mass.clamp_min(1e-12))
        result = dict(depth=depth.cpu().numpy(),mass=mass.cpu().numpy(),variance=variance.cpu().numpy(),
            nll=nll.cpu().numpy(),first_hit_probability=(torch.exp(-free_total)*mass).cpu().numpy())
        result['xyz'] = (self.origins.double()+depth[:,None]*self.directions.double()).cpu().numpy()
        if jacobian:
            count = len(values)
            result['depth_jac'] = self.hit.matrix(dmean.to(derivative.dtype)*derivative,count)
            optical_hit = self.hit.matrix(derivative,count)
            optical_free = self.free.matrix(dfree,count)
            # exp(-tau_total)/(1-exp(-tau_total)) = (1-mass)/mass.
            multiplier = ((1-mass)/mass.clamp_min(1e-12)).cpu().numpy()
            result['nll_jac'] = optical_free-optical_hit.multiply(multiplier[:,None])
        return result

    @torch.no_grad()
    def commit(self, values):
        values = torch.as_tensor(values,device=self.initial.device,dtype=self.initial.dtype)
        changed = (values-self.initial).abs()>1e-8
        ids = self.active_ids[changed]
        self.model._geo_grid_pts.flatten()[ids] = values[changed]
        if hasattr(self.model,'optimizer'):
            state = self.model.optimizer.state.get(self.model._geo_grid_pts,{})
            for name in ('exp_avg','exp_avg_sq'):
                if name in state:state[name].reshape(-1)[ids] = 0
        return int(len(ids))
