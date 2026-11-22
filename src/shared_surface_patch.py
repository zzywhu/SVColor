"""Persistent, track-free surface patches indexed by physical LiDAR returns."""
import numpy as np
from scipy.spatial import cKDTree
import torch


class SurfacePatchBank:
    def __init__(self, rays, seed=3721, limit=8192, radius=.08, state=None):
        xyz = rays.origins+rays.directions*rays.ranges[:,None]
        if state is not None:
            self.indices = np.asarray(state['indices']).copy()
            self.normals = np.asarray(state['normals']).copy()
        else:
            tree = cKDTree(xyz)
            cells = np.floor(xyz/.12).astype(np.int32)
            _,centers = np.unique(cells,axis=0,return_index=True)
            rng = np.random.default_rng(seed+501)
            centers = rng.permutation(centers)[:limit*3]
            _,near = tree.query(xyz[centers],k=48,workers=4)
            cloud = xyz[near].astype(float)
            centered = cloud-cloud.mean(1,keepdims=True)
            eigen,basis = np.linalg.eigh(centered.transpose(0,2,1)@centered/48)
            good = (eigen[:,0] < .02**2) & (eigen[:,1] > .004**2)
            centers,basis = centers[good],basis[good]
            normal = basis[:,:,0]
            direction = rays.origins[centers]-xyz[centers]
            normal *= np.where((normal*direction).sum(1)<0,-1.,1.)[:,None]
            offsets = np.stack((np.zeros_like(normal),basis[:,:,1],-basis[:,:,1],basis[:,:,2],-basis[:,:,2]),axis=1)*radius
            target = xyz[centers,None]+offsets
            distance,indices = tree.query(target.reshape(-1,3),k=1,workers=4)
            indices,distance = indices.reshape(-1,5),distance.reshape(-1,5)
            indices[:,0] = centers
            plane = abs(((xyz[indices]-xyz[centers,None])*normal[:,None]).sum(2))
            good = (distance<.035).all(1) & (plane<.025).all(1)
            self.indices = indices[good][:limit]
            self.normals = normal[good][:limit]
        self.xyz = xyz[self.indices]
        if len(self.indices)<32:
            raise ValueError('Insufficient LiDAR-supported local surface patches')

    def state_dict(self):
        return dict(indices=self.indices.copy(),normals=self.normals.copy())


@torch.no_grad()
def sample_images(images, poses, xyz, k, camera, point, jacobian=False):
    """Analytic image/projection Jacobians, preserving native pixel centers."""
    device,dtype = images.device,images.dtype
    c = torch.as_tensor(camera,device=device,dtype=torch.long)
    ids = torch.as_tensor(point,device=device,dtype=torch.long)
    p = torch.as_tensor(poses,device=device,dtype=dtype)
    x = torch.as_tensor(xyz,device=device,dtype=dtype)[ids]
    q = (p[c,:3,:3]@x[:,:,None]).squeeze(2)+p[c,:3,3]
    z = q[:,2:3].clamp_min(.01)
    xy = q[:,:2]/z
    calibration = images.new_tensor([k[0,0],k[1,1],k[0,2],k[1,2]])
    uv = xy*calibration[:2]+calibration[2:]
    h,w = images.shape[-2:]
    valid = (q[:,2]>.5)&(uv[:,0]>=2)&(uv[:,0]<w-3)&(uv[:,1]>=2)&(uv[:,1]<h-3)
    u,v = uv[:,0].clamp(0,w-1.01),uv[:,1].clamp(0,h-1.01)
    a,b = u.long(),v.long();du,dv = u-a,v-b
    tl,tr,bl,br = images[c,b,a],images[c,b,a+1],images[c,b+1,a],images[c,b+1,a+1]
    value = (tl*(1-du)+tr*du)*(1-dv)+(bl*(1-du)+br*du)*dv
    result = dict(value=value.cpu().numpy(),valid=valid.cpu().numpy(),uv=uv.cpu().numpy(),z=q[:,2].cpu().numpy())
    if jacobian:
        gradient = torch.stack(((tr-tl)*(1-dv)+(br-bl)*dv,(bl-tl)*(1-du)+(br-tr)*du),dim=1)
        gxy = gradient*calibration[:2]/z
        g = torch.cat((gxy,-(gxy*xy).sum(1,keepdim=True)),dim=1)
        result.update(camera_jac=torch.cat((torch.cross(q,g,dim=1),g),dim=1).cpu().numpy(),
            world_gradient=(p[c,:3,:3].transpose(1,2)@g[:,:,None]).squeeze(2).cpu().numpy())
    return result


@torch.no_grad()
def patch_visibility(images, depths, poses, xyz, normals, k):
    """Initial graph selection uses native render depth and texture support."""
    count,points = xyz.shape[:2]
    cameras = len(poses)
    visible = np.zeros((cameras,count),dtype=bool)
    flat = xyz.reshape(-1,3)
    for i in range(cameras):
        projection = sample_images(images,poses,flat,k,np.full(len(flat),i),np.arange(len(flat)))
        uv = torch.as_tensor(projection['uv'],device=depths.device)
        u = uv[:,0].round().long().clamp(0,depths.shape[2]-1)
        v = uv[:,1].round().long().clamp(0,depths.shape[1]-1)
        depth = depths[i,v,u].cpu().numpy()
        agreement = (depth>0)&(abs(depth-projection['z'])<.12+.015*projection['z'])
        mask = (projection['valid']&agreement).reshape(count,points).all(1)
        contrast = np.ptp(projection['value'].reshape(count,points),axis=1)>.025
        origin = np.linalg.inv(poses[i])[:3,3]
        direction = origin-xyz[:,0]
        incidence = (direction*normals).sum(1)/np.maximum(1e-6,np.linalg.norm(direction,axis=1))
        visible[i] = mask&contrast&(incidence>.2)
    return visible


def choose_graph(bank, images, depths, poses, k, settings, rng, train_ids=None, movable=None):
    """All cameras are eligible; the view cap is per surface, never per run."""
    proposal = rng.permutation(len(bank.indices))[:settings.surface_proposals]
    visibility = patch_visibility(images,depths,poses,bank.xyz[proposal],bank.normals[proposal],k)
    cameras = len(poses)
    template_views = np.arange(cameras) if train_ids is None else np.asarray(train_ids)
    eligible = visibility[template_views].sum(0)>=settings.surface_min_views
    moving = np.arange(cameras) if movable is None else np.asarray(movable)
    eligible &= visibility[moving].any(0)
    allowed = np.flatnonzero(eligible)
    if len(allowed)<32:
        raise ValueError('Insufficient shared visible LiDAR surface patches')
    # Seed proposals from every camera, then fill the remaining spatial pool.
    selected=[]; used=set()
    for camera in rng.permutation(moving):
        candidates = rng.permutation(np.flatnonzero(eligible&visibility[camera]))
        for candidate in candidates[:4]:
            if int(candidate) not in used:
                selected.append(int(candidate));used.add(int(candidate))
    for candidate in rng.permutation(allowed):
        if len(selected)>=settings.surface_patches:break
        if int(candidate) not in used:selected.append(int(candidate));used.add(int(candidate))
    # Balanced subsampling if the coverage seed itself exceeds the budget.
    if len(selected)>settings.surface_patches:
        selected=np.asarray(selected)[rng.choice(len(selected),settings.surface_patches,replace=False)].tolist()
    camera_count=np.zeros(cameras,dtype=int)
    obs_patch=[];obs_camera=[];kept=[]
    train_set=set(template_views.tolist())
    for candidate in selected:
        views=np.flatnonzero(visibility[:,candidate])
        priority=camera_count[views]+rng.random(len(views))
        order=views[np.argsort(priority)]
        if train_ids is not None:
            reference=[int(i) for i in order if int(i) in train_set][:settings.surface_min_views]
            query=[int(i) for i in order if int(i) not in train_set]
            views=np.asarray((reference+query)[:settings.surface_max_views],dtype=int)
            if not len(query):continue
        else:views=order[:settings.surface_max_views]
        patch=len(kept);kept.append(candidate)
        camera_count[views]+=1
        obs_patch.extend([patch]*len(views));obs_camera.extend(views.tolist())
    if len(kept)<32:raise ValueError('Insufficient shared visible LiDAR surface patches')
    return dict(bank_ids=proposal[kept],camera=np.asarray(obs_camera),patch=np.asarray(obs_patch),
        initial_visibility=visibility[:,kept],coverage=camera_count)


class SharedSurfacePhoto:
    def __init__(self, images, poses, k, graph, xyz, validation_fraction, rng, template_views=None,
                 fit_patch=None, good_patch=None, check_patch=None):
        self.images,self.k = images,k
        self.patch_count = len(graph['bank_ids'])
        self.camera = np.repeat(graph['camera'],5)
        self.patch = np.repeat(graph['patch'],5)
        self.point = np.repeat(graph['patch']*5,5)+np.tile(np.arange(5),len(graph['camera']))
        self.points = self.patch_count*5
        if fit_patch is None:
            check = rng.choice(self.patch_count,max(1,int(self.patch_count*validation_fraction)),replace=False)
            fit_patch = ~np.isin(np.arange(self.patch_count),check)
        good = np.ones(self.patch_count,dtype=bool) if good_patch is None else good_patch
        self.check_patch = (~fit_patch if check_patch is None else check_patch)&good
        self.fit_patch = fit_patch&good
        self.fit = self.fit_patch[self.patch]
        if template_views is None:
            self.template = np.ones(len(self.camera),dtype=bool)
            self.query = np.ones(len(self.camera),dtype=bool)
        else:
            self.template = np.isin(self.camera,template_views)
            self.query = ~self.template
        values=sample_images(images,poses,xyz,k,self.camera,self.point)['value']
        self.appearance=self.consensus(values)
        counts=np.bincount(self.camera[self.fit&self.query],minlength=len(poses))
        self.scale=np.sqrt(np.minimum(1.,128/np.maximum(1,counts[self.camera])))/.06
        self.base_validation=self.validation(poses,xyz)

    def consensus(self, values):
        good=self.template
        total=np.bincount(self.point[good],weights=values[good],minlength=self.points)
        count=np.bincount(self.point[good],minlength=self.points)
        return total/np.maximum(1,count)

    def sample(self, poses, xyz, appearance=None, jacobian=False):
        result=sample_images(self.images,poses,xyz,self.k,self.camera,self.point,jacobian)
        a=self.appearance if appearance is None else appearance
        result['residual']=(result['value']-a[self.point])*self.scale
        result['residual'][~result['valid']]=np.inf
        return result

    def validation(self, poses, xyz):
        value=sample_images(self.images,poses,xyz,self.k,self.camera,self.point)
        # Validation consensus never participates in the fit normal equations.
        a=self.consensus(value['value'])
        r=(value['value']-a[self.point])/.06
        cost=8*(np.sqrt(1+(r/2)**2)-1)
        cost[~value['valid']]=1e6
        mask=self.check_patch[self.patch]&self.query
        counts=np.bincount(self.camera[mask],minlength=len(poses))
        total=np.bincount(self.camera[mask],weights=cost[mask],minlength=len(poses))
        return dict(cost=total/np.maximum(1,counts),count=counts)
