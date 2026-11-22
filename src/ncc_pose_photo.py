"""Track-free planar patch NCC on frozen native SVRaster surfaces.

The map provides a world-space tangent plane for each selected source patch.
Both camera projections remain live during pose LM. No free landmarks, finite
differences or per-image exposure variables are introduced.
"""
import numpy as np
import torch

from src.shared_surface_patch import sample_images
from src.surface_patch_pose import SurfacePatchPhoto


def ncc_residual(a, b, sigma=.2, jacobian=False):
    """GeoSVR's squared correlation, represented as one smooth LS residual.

The epsilon in correlation matches upstream lncc. A tiny residual floor avoids
the singular square-root derivative at perfect correlation. Robustification is
performed by the existing camera solver, once per complete image patch.
"""
    ac=a-a.mean(1,keepdims=True);bc=b-b.mean(1,keepdims=True)
    aa=(ac*ac).sum(1);bb=(bc*bc).sum(1);cross=(ac*bc).sum(1)
    denominator=aa*bb+1e-10
    correlation=cross*cross/denominator
    residual=np.sqrt(np.maximum(0.,1-correlation)+1e-6)/sigma
    if not jacobian:return residual,None,None
    da=2*cross[:,None]/denominator[:,None]*bc-2*(cross*cross*bb/denominator**2)[:,None]*ac
    db=2*cross[:,None]/denominator[:,None]*ac-2*(cross*cross*aa/denominator**2)[:,None]*bc
    factor=-.5/(sigma*sigma*residual)
    return residual,da*factor[:,None],db*factor[:,None]


@torch.no_grad()
def rendered_world_normals(model, cameras, poses, ids, xyz, k):
    """Stream native density normals; never cache full-resolution normal maps."""
    from src.shared_svraster_ba import camera_with_pose
    result=np.zeros_like(xyz)
    for i in np.unique(ids):
        selected=np.flatnonzero(ids==i)
        camera=camera_with_pose(cameras[i],poses[i])
        package=model.render(camera,ss=1.,output_normal=True)
        q=xyz[selected]@poses[i,:3,:3].T+poses[i,:3,3]
        uv=q[:,:2]/q[:,2:]*k.diagonal()[:2]+k[:2,2]
        # Sources were lifted at integer pixel centers. No extra interpolation
        # is needed here; the world normal is sign-invariant for plane warping.
        uv=np.rint(uv).astype(int)
        normal=package['normal']
        u=torch.as_tensor(uv[:,0],device=normal.device).clamp(0,normal.shape[2]-1)
        v=torch.as_tensor(uv[:,1],device=normal.device).clamp(0,normal.shape[1]-1)
        result[selected]=normal[:,v,u].T.cpu().numpy()
    length=np.linalg.norm(result,axis=1,keepdims=True)
    return result/np.maximum(length,1e-8)


class NCCPatchPhoto:
    def __init__(self, base, poses, k, surface_query, normal_query, radius=3, sigma=.2):
        self.images,self.k,self.sigma=base.images,np.asarray(k),sigma
        if hasattr(base,'candidate_pixel_counts'):self.candidate_pixel_counts=base.candidate_pixel_counts
        a=base.a[::5].cpu().numpy();b=base.b[::5].cpu().numpy()
        center=base.xyz.reshape(-1,5,3)[:,0].cpu().numpy()
        normal=normal_query(a,center)
        q=(poses[a,:3,:3]@center[:,:,None]).squeeze(2)+poses[a,:3,3]
        uv=q[:,:2]/q[:,2:]*k.diagonal()[:2]+k[:2,2]
        y,x=np.mgrid[-radius:radius+1,-radius:radius+1]
        self.samples=x.size
        pixels=uv[:,None]+np.stack((x.ravel(),y.ravel()),axis=1)
        camera_ray=np.concatenate(((pixels-k[:2,2])/k.diagonal()[:2],np.ones((*pixels.shape[:2],1))),axis=2)
        c2w=np.linalg.inv(poses)
        origin=c2w[a,:3,3]
        ray=np.einsum('nij,nkj->nki',c2w[a,:3,:3],camera_ray)
        denominator=(ray*normal[:,None]).sum(2)
        numerator=((center-origin)*normal).sum(1)
        distance=numerator[:,None]/np.where(abs(denominator)>1e-8,denominator,1e-8)
        xyz=origin[:,None]+distance[:,:,None]*ray
        good=(np.linalg.norm(normal,axis=1)>.9)&(distance>.5).all(1)
        good &= (abs(denominator)/np.linalg.norm(ray,axis=2)>.2).all(1)
        # Reject mixed surfaces and occlusions using actual render-depth queries
        # in both views. Associations remain fixed for the following LM block.
        for begin in range(0,len(center),2048):
            part=slice(begin,begin+2048)
            points=xyz[part];valid=good[part].copy()
            for ids in (a[part],b[part]):
                q=np.einsum('nij,nkj->nki',poses[ids,:3,:3],points)+poses[ids,None,:3,3]
                pixel=q[...,:2]/np.maximum(q[...,2:],.01)*k.diagonal()[:2]+k[:2,2]
                _,measured,visible=surface_query(c2w,ids[:,None],pixel,k)
                ranges=np.linalg.norm(q,axis=2)
                valid &= (visible&(q[...,2]>.5)&(abs(measured-ranges)<.04+.01*ranges)).all(1)
            good[part]=valid
        self.xyz=xyz.astype(np.float32)
        self.source,self.target=a,b
        self.patch_count=len(a)
        values_a,values_b,visible=self._sample(poses,False)
        # Match upstream's initial NCC support threshold, fixed for line search.
        good &= visible & (np.std(values_a,axis=1)>.01)&(np.std(values_b,axis=1)>.01)
        score=ncc_residual(values_a,values_b,sigma=1.)[0]**2-1e-6
        good &= score<.9
        if not good.any():raise ValueError('No reliable planar NCC patches')
        self.xyz,self.source,self.target=self.xyz[good],a[good],b[good]
        self.groups=base.groups[good]
        self.patch_count=int(good.sum())
        self.a=torch.as_tensor(self.source,device=self.images.device)
        self.b=torch.as_tensor(self.target,device=self.images.device)
        self.columns=np.concatenate((6*self.source[:,None]+np.arange(6),6*self.target[:,None]+np.arange(6)),axis=1)
        self.target_patch_counts=np.bincount(self.target,minlength=len(poses))

    def _sample(self, poses, jacobian):
        values=[[],[]];jac=[[],[]];valid=[]
        for begin in range(0,self.patch_count,2048):
            part=slice(begin,begin+2048)
            xyz=self.xyz[part].reshape(-1,3)
            keep=np.ones(len(xyz),dtype=bool)
            for j,ids in enumerate((self.source[part],self.target[part])):
                sample=sample_images(self.images,poses,xyz,self.k,np.repeat(ids,self.samples),np.arange(len(xyz)),jacobian)
                values[j].append(sample['value'].reshape(-1,self.samples))
                keep &= sample['valid']
                if jacobian:jac[j].append(sample['camera_jac'].reshape(-1,self.samples,6))
            valid.append(keep.reshape(-1,self.samples).all(1))
        result=[np.concatenate(v).astype(float) for v in values]
        result.append(np.concatenate(valid))
        if jacobian:result.extend(np.concatenate(v).astype(float) for v in jac)
        return result

    def evaluate(self, poses, jacobian):
        a,b,valid,*projection=self._sample(poses,jacobian)
        residual,da,db=ncc_residual(a,b,self.sigma,jacobian)
        residual[~valid]=np.inf
        matrix=None
        if jacobian:
            matrix=np.concatenate(((da[:,:,None]*projection[0]).sum(1),
                                   (db[:,:,None]*projection[1]).sum(1)),axis=1)
        return residual,matrix,self.columns


def make_pose_patch(field, images, poses, k, rng, *, metric='gray', normal_query=None,
                    radius=3,sigma=.2,**kwargs):
    base=SurfacePatchPhoto(field,images,poses,k,rng,**kwargs)
    if metric=='gray':return base
    if metric!='ncc':raise ValueError('Unknown pose photometric metric')
    if normal_query is None or kwargs.get('surface_query') is None:
        raise ValueError('Planar NCC requires native rendered normals and depth queries')
    return NCCPatchPhoto(base,poses,k,kwargs['surface_query'],normal_query,radius,sigma)
