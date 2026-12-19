"""Geometry-only topology, probe poses, and discontinuity masks."""
import numpy as np


def return_band(step,settings):
    end=settings.get('band_anneal_end')
    if end is None:end=settings['steps']//2
    progress=max(0.,min(1.,(step-settings['warmup'])/max(1,end-settings['warmup'])))
    initial=settings['half_band'];final=settings['final_half_band'] or initial
    return initial+(final-initial)*progress


def select_scan_rows(scan_names,scan_ids,excluded,count):
    """Select time-ordered independent scans and remap their ray membership."""
    if count<=0:raise ValueError('Expected a positive scan count')
    available=np.asarray([i for i,name in enumerate(scan_names) if name not in set(excluded)],dtype=int)
    if len(available)<count:raise ValueError(f'Fewer than {count} independent audit scans')
    indices=available[np.linspace(0,len(available)-1,count,dtype=int)]
    mask=np.isin(scan_ids,indices)
    mapping=np.full(len(scan_names),-1,dtype=np.int32)
    mapping[indices]=np.arange(len(indices))
    return indices,mask,mapping[np.asarray(scan_ids)[mask]]


def supported_cells(origins,directions,ranges,level,*,bounds=None):
    hits=origins+directions*ranges[:,None]
    low=np.minimum(hits.min(0),origins.min(0));high=np.maximum(hits.max(0),origins.max(0))
    center,extent=((low+high)/2,float(np.max(high-low)+2.)) if bounds is None else bounds
    minimum=center.astype(float)-extent/2;side=1<<level
    if np.any(low < minimum) or np.any(high >= minimum+extent):
        raise ValueError('LiDAR observations exceed the requested field bounds')
    coords=np.floor((hits-minimum)/(extent/side)).astype(np.int64)
    # Local submaps include a two-cell margin. For these, integer strides
    # produce the exact 27-neighbour halo without 27 separate array filters.
    if len(coords)<=100000 and level<=20 and coords.min()>0 and coords.max()<side-1:
        dtype=np.int32 if level<=10 else np.int64
        strides=np.array([side**2,side,1],dtype=dtype)
        centers=np.unique(coords.astype(dtype) @ strides)
        offsets=(np.indices((3,3,3),dtype=dtype).reshape(3,-1).T-1) @ strides
        keys=np.unique(centers[:,None]+offsets).astype(np.int64)
        return center,extent,np.column_stack((keys//side**2,keys//side%side,keys%side))
    occupied=np.unique(coords,axis=0)
    parts=[]
    for offset in np.ndindex(3,3,3):
        cell=occupied+np.asarray(offset)-1;cell=cell[((cell>=0)&(cell<side)).all(1)]
        parts.append((cell[:,0]*side+cell[:,1])*side+cell[:,2])
    keys=np.unique(np.concatenate(parts));cells=np.column_stack((keys//side**2,keys//side%side,keys%side))
    return center,extent,cells


def probe_transforms(origin):
    transforms=[]
    for forward in np.r_[np.eye(3),-np.eye(3)]:
        down=np.array([0.,0.,-1.]) if abs(forward[2])<.9 else np.array([0.,1.,0.])
        right=np.cross(down,forward);right/=np.linalg.norm(right);down=np.cross(forward,right)
        pose=np.eye(4,dtype=np.float32);pose[:3,:3]=np.column_stack((right,down,forward));pose[:3,3]=origin
        transforms.append(pose)
    return transforms


def geometry_mask(depth,opacity,measured):
    import torch
    valid=torch.isfinite(depth)&torch.isfinite(measured)&(depth>.5)&(opacity>.8)&((depth-measured).abs()<.25)
    interior=torch.zeros_like(valid)
    center=depth[1:-1,1:-1]
    good=valid[1:-1,1:-1].clone()
    for neighbor,mask in [(depth[:-2,1:-1],valid[:-2,1:-1]),(depth[2:,1:-1],valid[2:,1:-1]),
                          (depth[1:-1,:-2],valid[1:-1,:-2]),(depth[1:-1,2:],valid[1:-1,2:])]:
        good&=mask&((neighbor-center).abs()<.05+.02*center)
    interior[1:-1,1:-1]=good
    return interior


def supported_normal_consistency(camera,package,mask,tolerance_deg=90.,reduction='valid'):
    """GeoSVR depth/normal factor with a loss mask, not zeroed depth geometry.

    Cutting holes in depth before differentiating creates artificial edges.
    Derive normals from the original rendered mean depth, then reduce only
    at LiDAR-supported centers whose full four-neighbor stencil is usable.
    """
    import torch
    depth=package['raw_depth'][0]
    alpha=1-package['raw_T'].detach().squeeze(0)
    derived=camera.depth2normal(depth,ks=3,tol_cos=float(np.cos(np.deg2rad(tolerance_deg))))
    good=(mask&torch.isfinite(derived).all(0)&(derived!=0).any(0)).detach()
    value=alpha.square()-(package['raw_normal']*derived*alpha).sum(0)
    count=int(good.sum())
    if not count:return value.sum()*0,0
    if reduction=='valid':return value[good].mean(),count
    if reduction=='image':return torch.where(good,value,0.).mean(),count
    raise ValueError('Unknown normal reduction')


class LiDARCellSupport:
    """Exact cell support from training returns expanded by a metric box margin.

    Cache integer cell keys per octree level. Never consult heldout returns,
    model density or a nearest-k approximation; keep every measured-hit cell.
    """
    def __init__(self,points,minimum,extent,margin):
        if not np.isfinite(margin) or margin<0:raise ValueError('Invalid support margin')
        self.points=np.asarray(points,dtype=np.float64)
        self.minimum=np.asarray(minimum,dtype=np.float64)
        self.extent=float(extent);self.margin=margin;self.keys={}

    def level_keys(self,level):
        if level not in self.keys:
            side=1<<int(level);size=self.extent/side
            offsets=np.linspace(-self.margin,self.margin,max(2,int(np.ceil(2*self.margin/size))+1)) if self.margin else [0.]
            keys=np.empty(0,dtype=np.int64)
            for offset in np.ndindex(*(len(offsets),)*3):
                shift=np.asarray([offsets[j] for j in offset])
                cells=np.floor((self.points+shift-self.minimum)/size).astype(np.int64)
                cells=cells[((cells>=0)&(cells<side)).all(1)]
                values=np.unique((cells[:,0]*side+cells[:,1])*side+cells[:,2])
                keys=np.union1d(keys,values)
            self.keys[level]=keys
        return self.keys[level]

    def keep(self,centers,levels):
        levels=np.asarray(levels).reshape(-1);keep=np.zeros(len(levels),bool)
        for level in np.unique(levels):
            selected=np.flatnonzero(levels==level);side=1<<int(level)
            cells=np.floor((np.asarray(centers)[selected]-self.minimum)/(self.extent/side)).astype(np.int64)
            codes=(cells[:,0]*side+cells[:,1])*side+cells[:,2]
            keys=self.level_keys(int(level));idx=np.searchsorted(keys,codes)
            keep[selected]=(idx<len(keys))&(keys[np.minimum(idx,max(0,len(keys)-1))]==codes) if len(keys) else False
        return keep
