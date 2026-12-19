"""Training-only surface anchors and exact coarse/fine density constraints."""
import numpy as np


def patch_geometry_loss(package,origins,directions,measured,points,normals,weights,old_reliable,scale=.03):
    """Metric point-to-MLS-patch loss; fill missing normal labels only.

    Legacy plane supervision is retained separately, at its original strength.
    Target points/normals are fixed estimates from training scans, never views
    or validation rays. Confidence-weighted losses are normalized by weight.
    """
    import torch
    import torch.nn.functional as F
    valid=(package['intersected']&(package['mass']>.5)&(weights>.05)&
           ((package['depth']-measured).abs()<.15)).detach()
    position=origins+package['depth'][:,None]*directions
    distance=((position-points)*normals).sum(1)
    zero=package['depth'].sum()*0
    def average(error,mask):
        w=weights[mask]
        return (error[mask]*w).sum()/w.sum().clamp_min(1e-8) if mask.any() else zero
    metric=average(F.smooth_l1_loss(distance/scale,torch.zeros_like(distance),reduction='none'),valid)
    normal_valid=valid&~old_reliable&(package['strength']>.05)
    angular=1-(package['normal']*normals).sum(1).abs().clamp_max(1)
    normal=average(angular,normal_valid)
    return metric,normal,int(valid.sum()),int(normal_valid.sum())


def face_patch_samples(left,right,axis,points,centers,sizes,support):
    """Nine points per supported face intersection, spanning a tangent segment.

    Include the old projected center and symmetric offsets of up to one third
    of a subface. Each point is reprojected/gated against its local LiDAR sheet;
    a normal disagreement rejects crease/layer crossings. Face area compensates
    for the larger number of faces at finer octree levels.
    """
    from src.progressive_geometry import project_surface_faces
    left,right,points,confidence=project_surface_faces(left,right,axis,points,centers,sizes,support)
    if not len(left):return left,right,points,confidence
    sizes=np.asarray(sizes).reshape(-1)
    axis=np.argmax(abs(np.asarray(centers)[left]-np.asarray(centers)[right]),axis=1)
    data=support.query(points,sizes[left]);normal=data['normal']
    face_normal=np.eye(3)[axis];tangent=np.cross(normal,face_normal)
    tangent/=np.linalg.norm(tangent,axis=1,keepdims=True).clip(1e-8)
    rows=[]
    for shift in np.linspace(-1/3,1/3,9):
        q=points+shift*sizes[left,None]*tangent
        lower=np.asarray(centers)[left]-.5*sizes[left,None];upper=lower+sizes[left,None]
        inside=((q>=lower-1e-7)&(q<=upper+1e-7)).all(1)
        local=support.query(q,sizes[left])
        residual=abs(((q-local['point'])*local['normal']).sum(1))
        agree=abs((normal*local['normal']).sum(1))>np.cos(np.deg2rad(15))
        good=inside&agree&local['sheet']&~local['free']&(residual<np.maximum(.015,local['sigma']))
        rows.append((left[good],right[good],q[good],(confidence*sizes[left]**2)[good]))
    result=tuple(np.concatenate([x[i] for x in rows]) for i in range(4))
    if len(result[3]):result[3][:]/=result[3].mean()
    return result


class FaceCycleSampler:
    """Visit every interface before reuse, without a full random GPU shuffle."""
    def __init__(self,count,device):
        self.count=count;self.offset=0
        rng=np.random.default_rng(7106)
        step=int(rng.integers(1,max(2,count)))
        while np.gcd(step,count)!=1:step+=1
        self.step=step;self.device=device

    def sample(self,batch):
        import torch
        ids=torch.arange(self.offset,self.offset+min(batch,self.count),device=self.device)
        self.offset=(self.offset+len(ids))%self.count
        return (ids*self.step)%self.count


def hanging_node_constraints(centers,sizes,levels,keys,left,right,axis):
    """Linear bindings for all hanging face vertices, not just sampled points.

    Constraints are ordered from coarse to fine. Duplicate edge vertices use
    the coarsest incident face; its edge interpolation agrees with adjacent
    same-level faces because their corner indices are already shared.
    """
    centers=np.asarray(centers);sizes=np.asarray(sizes).reshape(-1);levels=np.asarray(levels).reshape(-1)
    mask=levels[left]>levels[right];left,right,axis=left[mask],right[mask],axis[mask]
    bits=np.array(list(np.ndindex(2,2,2)))
    corner=centers[left,None]+(bits[None]-.5)*sizes[left,None,None]
    face=centers[left]+np.eye(3)[axis]*np.sign((centers[right]-centers[left])[np.arange(len(left)),axis])[:,None]*sizes[left,None]*.5
    on_face=abs((corner-face[:,None])[np.arange(len(left))[:,None],np.arange(8)[None],axis[:,None]])<1e-6
    row,slot=np.where(on_face);target=keys[left[row],slot]
    uv=(corner[row,slot]-(centers[right[row]]-.5*sizes[right[row],None]))/sizes[right[row],None]
    basis=np.stack((1-uv,uv),axis=-1)
    weights=np.prod(np.take_along_axis(basis[:,None],bits[None,:,:,None],axis=3)[...,0],axis=2)
    parent=keys[right[row]];self_weight=(weights*(parent==target[:,None])).sum(1)
    use=self_weight<1-1e-7
    target,parent,weights,level=target[use],parent[use],weights[use],levels[right[row]][use]
    order=np.argsort(level,kind='stable');_,first=np.unique(target[order],return_index=True);order=order[first]
    target,parent,weights,level=target[order],parent[order],weights[order],level[order]
    return [(target[level==x],parent[level==x],weights[level==x]) for x in np.unique(level)]


class HangingNodeBindings:
    """Exact constrained forward values and reverse chain rule for native CUDA.

    Density remains the native leaf tensor consumed by both renderers. Project
    before/after each optimizer step, and accumulate hanging-node gradients into
    parent corners before Adam. Thus native CUDA needs no renderer changes.
    """
    def __init__(self,layers,device):
        import torch
        self.layers=[(torch.as_tensor(t,device=device,dtype=torch.long),
                      torch.as_tensor(p,device=device,dtype=torch.long),
                      torch.as_tensor(w,device=device,dtype=torch.float32)) for t,p,w in layers]
        self.count=sum(len(t) for t,_,_ in self.layers)

    def project(self,density):
        import torch
        with torch.no_grad():
            value=density.flatten()
            for target,parent,weight in self.layers:value[target]=(value[parent]*weight).sum(1)

    def backward(self,density):
        import torch
        with torch.no_grad():
            grad=density.grad.flatten()
            for target,parent,weight in reversed(self.layers):
                contribution=grad[target,None]*weight
                grad[target]=0
                grad.index_add_(0,parent.flatten(),contribution.flatten())
