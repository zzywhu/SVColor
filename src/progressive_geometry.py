"""LiDAR-supported octree refinement, surface support and shared-face samples."""
import hashlib

import numpy as np
from scipy.spatial import cKDTree

from src.pure_geometry_helpers import LiDARCellSupport


class ResolutionSurfaceSupport(LiDARCellSupport):
    """Keep hits and small supported sheet patches, rejecting measured free space.

    Surface anchors are training returns with reliable tangent directions. Their
    sensor origins retain the provenance needed for conservative free-space
    votes. No model density, camera images or heldout points enter the mask.
    """
    def __init__(self,points,origins,scan_ids,normals,weights,minimum,extent):
        super().__init__(points,minimum,extent,0.)
        valid=np.flatnonzero((np.asarray(weights)>.05)&(np.linalg.norm(normals,axis=1)>.5))
        if not len(valid):raise ValueError('Surface support needs reliable training tangents')
        order=valid[np.argsort(-np.asarray(weights)[valid],kind='stable')]
        _,first=np.unique(np.floor(np.asarray(points)[order]/.04).astype(np.int64),axis=0,return_index=True)
        ids=order[first]
        self.anchors=np.asarray(points)[ids].astype(np.float64);self.normals=np.asarray(normals)[ids].astype(np.float64)
        self.weights=np.asarray(weights)[ids];self.origins=np.asarray(origins)[ids];self.scans=np.asarray(scan_ids)[ids]
        direction=self.anchors-self.origins;self.directions=direction/np.linalg.norm(direction,axis=1,keepdims=True).clip(1e-8)
        self.tree=cKDTree(self.anchors);self._last_key=None;self._last_value=None;self.last_report={}

    def query(self,centers,sizes):
        centers=np.asarray(centers);sizes=np.asarray(sizes).reshape(-1);parts=[]
        for begin in range(0,len(centers),32768):
            c=centers[begin:begin+32768];s=sizes[begin:begin+32768]
            distance,ids=self.tree.query(c,k=min(8,len(self.anchors)),workers=4)
            if ids.ndim==1:ids=ids[:,None];distance=distance[:,None]
            p=self.anchors[ids];n=self.normals[ids];normal=n[:,0];point=p[:,0]
            dot=abs((n*normal[:,None]).sum(2))
            agreement=(dot>np.cos(np.deg2rad(30)))&(distance<np.maximum(.08,1.5*s[:,None]))
            weight=self.weights[ids[:,0]]
            # A conservative metric band inferred from patch confidence, with
            # a1cm floor. Confidence also includes coverage, so low coverage
            # cannot spuriously authorize finer-than-noise geometry.
            sigma=np.maximum(.01,.015*np.sqrt(-np.log(weight.clip(1e-5,1.))))
            delta=c-point;plane=abs((delta*normal).sum(1))
            sheet=(agreement.sum(1)>=2)&(distance[:,0]<np.maximum(.08,1.5*s))
            sheet&=plane<.5*s*abs(normal).sum(1)+sigma
            before=((p-c[:,None])*self.directions[ids]).sum(2)
            perpendicular=np.linalg.norm(c[:,None]-p+before[...,None]*self.directions[ids],axis=2)
            free=(before>.8660254*s[:,None]+.03)&(perpendicular<.45*s[:,None])
            ordered=np.sort(np.where(free,self.scans[ids],-1),axis=1)
            votes=((ordered[:,1:]!=ordered[:,:-1])&(ordered[:,1:]>=0)).sum(1)+(ordered[:,0]>=0)
            parts.append(dict(point=point,normal=normal,confidence=weight,sigma=sigma,sheet=sheet,free=votes>=2))
        return {key:np.concatenate([p[key] for p in parts]) for key in parts[0]} if parts else {}

    def describe(self,centers,levels):
        centers=np.asarray(centers);levels=np.asarray(levels).reshape(-1)
        key=hashlib.sha256(centers.tobytes()+levels.tobytes()).digest()
        if key!=self._last_key:
            self._last_value=self.query(centers,self.extent/np.exp2(levels.astype(float)))
            self._last_key=key
        return self._last_value

    def keep(self,centers,levels):
        hit=super().keep(centers,levels);data=self.describe(centers,levels)
        patch=data['sheet']&~data['free'];keep=hit|patch
        self.last_report=dict(direct_hit_cells=int(hit.sum()),supported_empty_cells=int((patch&~hit).sum()),
            free_space_rejected=int((data['sheet']&data['free']&~hit).sum()),surface_anchors=len(self.anchors))
        return keep


def shared_faces(centers,sizes,levels,lookup):
    """One sample per touching subface, including coarse/fine interfaces.

    Query from every fine leaf toward its neighbor. Coarse-to-fine duplicates
    are excluded, so all four fine subfaces of a2:1 interface are retained.
    """
    centers=np.asarray(centers);sizes=np.asarray(sizes).reshape(-1);levels=np.asarray(levels).reshape(-1)
    parts=[]
    for axis in range(3):
        for sign in (-1,1):
            for begin in range(0,len(centers),65536):
                ids=np.arange(begin,min(len(centers),begin+65536));q=centers[ids].copy()
                q[:,axis]+=sign*sizes[ids]*.501
                other=np.asarray(lookup(q));valid=other>=0;neighbor=other.clip(0)
                valid&=(levels[ids]>levels[neighbor])|((levels[ids]==levels[neighbor])&(ids<neighbor))
                ids=ids[valid];other=other[valid]
                q=centers[ids].copy();q[:,axis]+=sign*sizes[ids]*.5
                parts.append((ids,other,np.full(len(ids),axis,dtype=np.int8),q))
    return tuple(np.concatenate([p[i] for p in parts]) for i in range(4))


def balance_selection(selected,left,right,levels):
    """Remove proposed splits until all existing face neighbors remain2:1."""
    selected=np.asarray(selected,dtype=bool).copy();levels=np.asarray(levels).reshape(-1).astype(int)
    for _ in range(int(levels.max()-levels.min())+2):
        future=levels+selected
        bad=abs(future[left]-future[right])>1
        if not bad.any():return selected
        high=np.where(future[left[bad]]>future[right[bad]],left[bad],right[bad])
        if not selected[high].any():raise ValueError('Input octree already violates2:1 balance')
        selected[high]=False
    raise RuntimeError('Could not balance refinement selection')


def project_surface_faces(left,right,axis,points,centers,sizes,support):
    """Move each face center to the intersection with a nearby supported sheet."""
    sizes=np.asarray(sizes).reshape(-1);small=sizes[left];data=support.query(points,small)
    normal=data['normal'];q=data['point'].copy();q[np.arange(len(q)),axis]=points[np.arange(len(q)),axis]
    tangent=normal.copy();tangent[np.arange(len(q)),axis]=0
    error=((q-data['point'])*normal).sum(1)
    q-=error[:,None]*tangent/(tangent*tangent).sum(1)[:,None].clip(1e-8)
    q=np.maximum(q,centers[left]-.5*small[:,None]);q=np.minimum(q,centers[left]+.5*small[:,None])
    q[np.arange(len(q)),axis]=points[np.arange(len(q)),axis]
    residual=abs(((q-data['point'])*normal).sum(1))
    valid=data['sheet']&~data['free']&(residual<np.maximum(.015,data['sigma']))
    valid&=np.linalg.norm(q-data['point'],axis=1)<np.maximum(.08,1.5*small)
    return left[valid],right[valid],q[valid],data['confidence'][valid]


def interface_loss(density,keys,minimum,size,left,right,points,weight):
    """Soft density and signed normal agreement at the SAME shared-face point."""
    import torch
    import torch.nn.functional as F
    density=density.flatten()
    values=[];normals=[];strengths=[]
    for ids in (left,right):
        corners=density[keys[ids].long()]
        uv=((points-minimum[ids])/size[ids]).clamp(0,1)
        basis=torch.stack((1-uv,uv),dim=-1);x,y,z=basis.unbind(1)
        values.append(((x[:,:,None,None]*y[:,None,:,None]*z[:,None,None,:]).flatten(1)*corners).sum(1))
        gradient=[]
        for axis in range(3):
            factors=list(basis.unbind(1));factors[axis]=uv.new_tensor([-1.,1.]).expand(len(uv),2)
            x,y,z=factors
            gradient.append(((x[:,:,None,None]*y[:,None,:,None]*z[:,None,None,:]).flatten(1)*corners).sum(1))
        gradient=torch.stack(gradient,dim=1)/size[ids];strength=gradient.norm(dim=1)
        normals.append(F.normalize(gradient,dim=1));strengths.append(strength)
    valid=((strengths[0]>.05)&(strengths[1]>.05)).detach()
    denom=weight.sum().clamp_min(1.)
    seam=(F.smooth_l1_loss(values[0],values[1],reduction='none')*weight).sum()/denom
    angular=(1-(normals[0]*normals[1]).sum(1).clamp(-1,1))
    normal=(angular*weight*valid).sum()/(weight*valid).sum().clamp_min(1.)
    return seam,normal,int(valid.sum())
