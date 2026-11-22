"""Training-LiDAR support for frozen-field photometric camera BA.

Geometry support is independent of the rendered field. Return mass is a soft
weight in the same range band used by density training, never an admission gate
for geometrically supported observations. Associations and weights stay fixed
within each BA block.
"""
import hashlib

import numpy as np
from scipy.spatial import cKDTree
import torch


def return_reliability(probability):
    """A valid LiDAR surface retains base information even in an immature field."""
    q=np.nan_to_num(np.asarray(probability,dtype=float),nan=0.,posinf=1.,neginf=0.).clip(0,1)
    return .5+.5*q


def stratified_indices(uv,depth,gradient,valid,rng,count,image_size):
    """Balance 6x6 image cells, depth tertiles and four gradient directions."""
    ids=np.flatnonzero(valid)
    if not len(ids):return ids
    width,height=image_size
    xy=np.floor(uv[ids]/[width,height]*6).astype(int).clip(0,5)
    cell=xy[:,0]+6*xy[:,1]
    bins=np.searchsorted(np.quantile(depth[ids],[1/3,2/3]),depth[ids],side='right')
    angle=np.mod(np.arctan2(gradient[ids,1],gradient[ids,0]),np.pi)
    direction=np.floor(angle/np.pi*4).astype(int).clip(0,3)
    space=np.zeros(36,int);ranges=np.zeros(3,int);directions=np.zeros(4,int)
    selected=[];jitter=rng.random(len(ids))*.01;available=np.ones(len(ids),bool)
    for _ in range(min(count,len(ids))):
        score=4*space[cell]+ranges[bins]+directions[direction]+jitter
        score[~available]=np.inf;j=int(np.argmin(score));selected.append(ids[j]);available[j]=False
        space[cell[j]]+=1;ranges[bins[j]]+=1;directions[direction[j]]+=1
    return np.asarray(selected,dtype=int)


class LiDARSupportBank:
    config=dict(version=3,fit_spacing_m=.04,center_spacing_m=.08,neighbors=128,
        max_neighborhood_m=.40,max_plane_std_m=.03,max_plane_ratio=.15,
        max_radius_m=.12,min_radius_m=.025,minimum_scan_count=2,atlas_cell_pixels=3,
        minimum_incidence=.25,return_mass_policy='soft weight0.5+0.5*q; no probability rejection',
        return_band='same lidar_band as density training; independent of voxel level')

    def __init__(self,rays):
        points=(rays.origins+rays.directions*rays.ranges[:,None]).astype(np.float32)
        def thin(spacing):return np.unique(np.floor(points/spacing).astype(np.int32),axis=0,return_index=True)[1]
        self.occluders=points[thin(.04)]
        centers=thin(.08);tree=cKDTree(self.occluders)
        candidate_count=len(centers)
        kept=[];normals=[];eigenvalues=[]
        # A24point neighborhood at4cm spacing was smaller than the fused
        # cloud thickness. Fit a wider neighborhood, rejecting curvature by
        # its absolute residual; chunk queries to bound host memory.
        for begin in range(0,len(centers),16384):
            ids=centers[begin:begin+16384]
            distance,nearest=tree.query(points[ids],k=128,workers=4)
            cloud=self.occluders[nearest].astype(np.float64);mean=cloud.mean(1)
            centered=cloud-mean[:,None]
            eigen,basis=np.linalg.eigh(centered.transpose(0,2,1)@centered/128)
            normal=basis[:,:,0];residual=abs(((points[ids]-mean)*normal).sum(1))
            good=(distance[:,-1]<.40)&(eigen[:,0]<.03**2)&(eigen[:,0]<.15*eigen[:,1])&\
                (eigen[:,1]>.008**2)&(residual<.04)
            kept.append(ids[good]);normals.append(normal[good]);eigenvalues.append(eigen[good])
        centers=np.concatenate(kept);normal=np.concatenate(normals);eigen=np.concatenate(eigenvalues)
        # Verify nearby raw returns from at least two training scans. Their IDs
        # are never taken from held-out scans or camera colors.
        raw_tree=cKDTree(points);distance,near=raw_tree.query(points[centers],k=16,workers=4)
        scans=rays.ray_scan_ids[near]
        near_plane=abs(((points[near]-points[centers,None])*normal[:,None]).sum(2))<.03
        confirmed=((scans!=rays.ray_scan_ids[centers,None])&(distance<.08)&near_plane).any(1)
        radius=np.minimum(.12,2*np.sqrt(eigen[:,1]))
        confirmed&=radius>=.025
        self.points=points[centers[confirmed]];self.normals=normal[confirmed].astype(np.float32)
        self.radius=radius[confirmed].astype(np.float32)
        if len(self.points)<32:raise ValueError('Insufficient reliable training LiDAR surfels for BA')
        digest=hashlib.sha256()
        for value in (self.points,self.normals,self.radius,self.occluders):digest.update(value.tobytes())
        self.identity=digest.hexdigest()
        self.report=dict(config=self.config,training_returns=len(points),occluders=len(self.occluders),
            candidate_centers=candidate_count,plane_reliable=len(centers),
            cross_scan_confirmed=int(confirmed.sum()),
            radius_quantiles=np.quantile(self.radius,[0,.1,.5,.9,1]).tolist(),
            surfels=len(self.points),identity=self.identity,source='Training scans only; fixed physical trajectory')


class LiDARSupportAtlas:
    """Small camera-space lookup, then exact finite-plane ray intersection.

    The3px lookup rasterizes finite projected disks, then tests exact rays.
    Near-camera disks are conservatively capped at8lookup cells in radius;
    a lookup never grants support beyond the measured finite disk.
    Non-planar raw returns are retained in the independent occlusion z-buffer.
    """
    @torch.no_grad()
    def __init__(self,bank,poses,k,image_size,device):
        self.bank=bank;self.width,self.height=image_size;self.cell=3
        self.grid_width=(self.width+2)//3;self.grid_height=(self.height+2)//3
        self.k=torch.as_tensor(k,dtype=torch.float32,device=device)
        self.points=torch.as_tensor(bank.points,device=device);self.normals=torch.as_tensor(bank.normals,device=device)
        self.radius=torch.as_tensor(bank.radius,device=device)
        occluders=torch.as_tensor(bank.occluders,device=device)
        poses=torch.as_tensor(poses,dtype=torch.float32,device=device)
        self.poses=poses;self.c2w=torch.linalg.inv(poses)
        cells=self.grid_width*self.grid_height
        self.indices=torch.full((len(poses),cells),-1,dtype=torch.int32,device=device)
        self.front=torch.full((len(poses),cells),torch.inf,device=device)
        stencils={r:torch.cartesian_prod(torch.arange(-r,r+1,device=device),torch.arange(-r,r+1,device=device))
                  for r in (1,2,4,8)}
        for i,p in enumerate(poses):
            q=occluders@p[:3,:3].T+p[:3,3]
            uv=q[:,:2]/q[:,2:].clamp_min(.01)*self.k.diagonal()[:2]+self.k[:2,2]
            xy=torch.floor(uv/3).long()
            keep=(q[:,2]>.5)&(xy[:,0]>=0)&(xy[:,0]<self.grid_width)&(xy[:,1]>=0)&(xy[:,1]<self.grid_height)
            slot=xy[keep,1]*self.grid_width+xy[keep,0]
            self.front[i].scatter_reduce_(0,slot,q[keep,2],reduce='amin',include_self=True)
            q=self.points@p[:3,:3].T+p[:3,3];normal=self.normals@p[:3,:3].T
            uv=q[:,:2]/q[:,2:].clamp_min(.01)*self.k.diagonal()[:2]+self.k[:2,2]
            keep=(q[:,2]>.5)&(q[:,2]<30)&(uv[:,0]>-3)&(uv[:,0]<self.width+3)&(uv[:,1]>-3)&(uv[:,1]<self.height+3)
            ids=keep.nonzero(as_tuple=True)[0]
            extent=(self.k[0,0]*self.radius[ids]/(q[ids,2]-self.radius[ids]).clamp_min(.2)*
                    (1+q[ids,:2].norm(dim=1)/q[ids,2]).sqrt()/3).ceil().long().clamp(1,8)
            slots=[];depths=[];surfaces=[]
            for previous,radius in ((0,1),(1,2),(2,4),(4,8)):
                group=ids[(extent>previous)&(extent<=radius)]
                if not len(group):continue
                offsets=stencils[radius]
                xy=torch.floor(uv[group,None]/3).long()+offsets[None]
                pixel=(xy.float()+.5)*3
                local=torch.cat(((pixel-self.k[:2,2])/self.k.diagonal()[:2],torch.ones_like(pixel[:,:,:1])),2)
                denominator=(normal[group,None]*local).sum(2)
                z=(normal[group]*q[group]).sum(1)[:,None]/torch.where(denominator.abs()>.01,denominator,torch.ones_like(denominator))
                hit=local*z[:,:,None]
                footprint=(hit-q[group,None]).norm(dim=2)<=self.radius[group,None]+2*z/self.k[0,0]
                valid=(xy[:,:,0]>=0)&(xy[:,:,0]<self.grid_width)&(xy[:,:,1]>=0)&(xy[:,:,1]<self.grid_height)&\
                    (z>.5)&(denominator.abs()/local.norm(dim=2)>.25)&footprint
                slots.append((xy[:,:,1]*self.grid_width+xy[:,:,0])[valid])
                depths.append(z[valid]);surfaces.append(group[:,None].expand(-1,len(offsets))[valid])
            if not slots:continue
            slot=torch.cat(slots);z=torch.cat(depths);surfel=torch.cat(surfaces)
            nearest=torch.full((cells,),torch.inf,device=device)
            nearest.scatter_reduce_(0,slot,z,reduce='amin',include_self=True)
            winner=z==nearest[slot]
            index=torch.full((cells,),len(bank.points),dtype=torch.long,device=device)
            index.scatter_reduce_(0,slot[winner],surfel[winner],reduce='amin',include_self=True)
            self.indices[i]=torch.where(index<len(bank.points),index,-1).int()

    @torch.no_grad()
    def query(self,c2w,camera_ids,pixels,k):
        shape=pixels.shape[:-1];device=self.points.device
        ids=torch.as_tensor(np.broadcast_to(camera_ids,shape).ravel().copy(),device=device,dtype=torch.long)
        uv=torch.as_tensor(pixels.reshape(-1,2),device=device,dtype=torch.float32)
        xy=torch.floor(uv/3).long();inside=(uv>=0).all(1)&(uv<uv.new_tensor([self.width,self.height])).all(1)
        slot=xy[:,1].clamp(0,self.grid_height-1)*self.grid_width+xy[:,0].clamp(0,self.grid_width-1)
        surfel=self.indices[ids,slot].long();safe=surfel.clamp_min(0)
        local=torch.cat(((uv-self.k[:2,2])/self.k.diagonal()[:2],torch.ones_like(uv[:,:1])),1)
        direction=(self.c2w[ids,:3,:3]@local[:,:,None]).squeeze(2);origin=self.c2w[ids,:3,3]
        normal=self.normals[safe];denominator=(normal*direction).sum(1)
        z=((self.points[safe]-origin)*normal).sum(1)/torch.where(denominator.abs()>.01,denominator,torch.ones_like(denominator))
        world=origin+z[:,None]*direction
        nc=(self.poses[ids,:3,:3]@normal[:,:,None]).squeeze(2)
        tolerance=(3*self.bank.config['max_plane_std_m']+1.5*z/self.k[0,0]*nc[:,:2].norm(dim=1)/nc[:,2].abs().clamp_min(.15)).clamp_max(.15)
        valid=inside&(surfel>=0)&(z>.5)&(z<30)&(denominator.abs()/direction.norm(dim=1)>.25)&\
            ((world-self.points[safe]).norm(dim=1)<self.radius[safe])&(z<=self.front[ids,slot]+tolerance)
        # All four bilinear footprint corners must remain inside this finite
        # plane and in front of the independent raw-return occlusion buffer.
        for dx,dy in ((0,0),(1,0),(0,1),(1,1)):
            corner=uv.floor()+uv.new_tensor([dx,dy])
            local_corner=torch.cat(((corner-self.k[:2,2])/self.k.diagonal()[:2],torch.ones_like(corner[:,:1])),1)
            ray=(self.c2w[ids,:3,:3]@local_corner[:,:,None]).squeeze(2)
            denom=(normal*ray).sum(1)
            zz=((self.points[safe]-origin)*normal).sum(1)/torch.where(denom.abs()>.01,denom,torch.ones_like(denom))
            hit=origin+zz[:,None]*ray
            cell=torch.floor(corner/3).long()
            address=cell[:,1].clamp(0,self.grid_height-1)*self.grid_width+cell[:,0].clamp(0,self.grid_width-1)
            valid&=((hit-self.points[safe]).norm(dim=1)<self.radius[safe])&(zz>0)&\
                (denom.abs()/ray.norm(dim=1)>.25)&(zz<=self.front[ids,address]+tolerance)
        return (world.cpu().numpy().reshape(*shape,3),
            (z*direction.norm(dim=1)).cpu().numpy().reshape(shape),valid.cpu().numpy().reshape(shape))


class LiDARSupportedSurface:
    """Return the SVRaster surface only where independently LiDAR supported."""
    def __init__(self,atlas,depths,field,*,lidar_band=.15):
        from src.shared_svraster_ba import RenderedSurface
        self.atlas=atlas;self.rendered=RenderedSurface(depths);self.field=field
        if not np.isfinite(lidar_band) or lidar_band<=0:raise ValueError('Expected positive finite LiDAR half-band')
        self.band=float(lidar_band)
        self.source_pixels=None;self.statistics=dict(mass_rays=0,mass_passed=0)

    def __call__(self,c2w,ids,uv,k):
        xyz,r,valid=self.rendered(c2w,ids,uv,k)
        _,measured,supported=self.atlas.query(c2w,ids,uv,k)
        before=valid&supported&(abs(r-measured)<self.band)
        valid=before.copy()
        if uv.ndim>=3 and uv.shape[-2]==5:
            camera=np.broadcast_to(ids,uv.shape[:-1]).ravel().copy()
            pixel=torch.as_tensor(uv.reshape(-1,2),device=self.atlas.points.device)
            cell=torch.floor(pixel/3).long()
            address=cell[:,1].clamp(0,self.atlas.grid_height-1)*self.atlas.grid_width+cell[:,0].clamp(0,self.atlas.grid_width-1)
            slot=self.atlas.indices[torch.as_tensor(camera,device=pixel.device),address].long().clamp_min(0)
            normal=self.atlas.normals[slot].reshape(*uv.shape[:-1],3)
            continuous=((normal*normal[...,0:1,:]).sum(-1).abs()>np.cos(np.deg2rad(15))).all(-1).cpu().numpy()
            valid&=continuous[...,None]
            label='proposal' if uv.ndim==4 and uv.shape[1]>128 else 'source' if uv.ndim==4 else 'target'
            values=dict(samples=int(supported.size),
                lidar_pixels=int(supported.sum()),render_pixels=int((r>0).sum()),
                agreed_pixels=int(before.sum()),complete_before_normal=int(before.all(-1).sum()),
                complete_after_normal=int(valid.all(-1).sum()))
            previous=self.statistics.setdefault(label+'_stage_counts',{key:0 for key in values})
            for key,value in values.items():previous[key]+=value
        return xyz,r,valid

    @torch.no_grad()
    def candidates(self,images,rng,centers):
        """Draw unique candidates from textured LiDAR footprint cells directly."""
        n,h,w=images.shape;budget=centers*16
        result=np.full((n,budget,2),10,dtype=int);self.candidate_valid=np.zeros((n,budget),bool)
        pools=[]
        for i in range(n):
            coarse=self.atlas.indices[i].reshape(self.atlas.grid_height,self.atlas.grid_width)>=0
            footprint=coarse.repeat_interleave(3,0).repeat_interleave(3,1)[:h,:w]
            contrast=(images[i,2:-2,4:]-images[i,2:-2,:-4]).abs()+\
                     (images[i,4:,2:-2]-images[i,:-4,2:-2]).abs()
            mask=footprint.clone();mask[:10]=False;mask[-10:]=False;mask[:,:10]=False;mask[:,-10:]=False
            mask[2:-2,2:-2]&=contrast>.025
            mask&=self.rendered.depth[i]>0
            y,x=mask.nonzero(as_tuple=True);xy=torch.stack((x,y),1).cpu().numpy();pools.append(len(xy))
            count=min(budget,len(xy))
            if count:
                chosen=rng.choice(len(xy),count,replace=False)
                result[i,:count]=xy[chosen];self.candidate_valid[i,:count]=True
        self.statistics['candidate_texture_pool']=int(sum(pools))
        return result

    @torch.no_grad()
    def return_probability(self,c2w,ids,uv,k,eligible):
        xyz,measured,geometry=self.atlas.query(c2w,ids,uv,k)
        shape=uv.shape[:-1];camera=np.broadcast_to(ids,shape).ravel()
        selected=np.flatnonzero((geometry&eligible).ravel());result=np.zeros(np.prod(shape),dtype=float)
        device=self.field.keys.device
        for begin in range(0,len(selected),4096):
            index=selected[begin:begin+4096];cam=camera[index]
            hit=torch.as_tensor(xyz.reshape(-1,3)[index],device=device)
            origin=torch.as_tensor(c2w[cam,:3,3],device=device,dtype=torch.float32)
            direction=torch.nn.functional.normalize(hit-origin,dim=1)
            leaf=self.field.lookup(hit)
            distance=torch.as_tensor(measured.ravel()[index],device=device)
            covered=leaf>=0
            if not covered.any():continue
            package=self.field.integrate(origin[covered],direction[covered],distance[covered],self.band,surface=False)
            probability=torch.where(package['hit_supported'],torch.exp(-package['nll']),0.).clamp(0,1)
            result[index[covered.cpu().numpy()]]=probability.cpu().numpy()
        self.statistics['mass_rays']+=len(selected)
        # Retain the old gate count only as a diagnostic for comparison.
        self.statistics['mass_passed']+=int((result>=.70).sum())
        self.statistics['mass_probability_sum']=self.statistics.get('mass_probability_sum',0.)+float(result.sum())
        self.statistics['return_band_m']=self.band
        return result.reshape(shape)

    def select(self,c2w,candidates,contrast,gradient,k,rng,centers):
        valid=np.zeros(contrast.shape,bool);depth=np.zeros(contrast.shape)
        for begin in range(0,len(c2w),16):
            ids=np.arange(begin,min(begin+16,len(c2w)))[:,None,None]
            patch=candidates[begin:begin+16,:,None,:]+np.array([[0,0],[-2,0],[2,0],[0,-2],[0,2]])
            _,r,good=self(c2w,ids,patch,k)
            valid[begin:begin+16]=good.all(2)&(contrast[begin:begin+16]>.025)&\
                (np.ptp(r,axis=2)<.07+.025*r[:,:,0])&self.candidate_valid[begin:begin+16]
            depth[begin:begin+16]=r[:,:,0]
        self.statistics['source_candidate_patches']=int(valid.sum())
        order=[];self.selected_valid=np.zeros((len(c2w),centers),bool)
        for i in range(len(c2w)):
            chosen=stratified_indices(candidates[i],depth[i],gradient[i],valid[i],rng,centers,
                (self.atlas.width,self.atlas.height))
            # Pad with existing candidates, but validity is rechecked on all
            # five samples; unsupported positions are never a fallback factor.
            fill=np.setdiff1d(np.arange(len(candidates[i])),chosen)[:centers-len(chosen)]
            order.append(np.r_[chosen,fill])
            self.selected_valid[i,:len(chosen)]=True
        return np.asarray(order)
