"""Native GeoSVR density training; run with native src/CUDA before repo root."""
import json
import hashlib
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import svraster_cuda
from scipy.spatial import cKDTree

from src.config import cfg
from src.cameras import MiniCam
from src.sparse_voxel_model import SparseVoxelModel
from src.utils import octree_utils
from src.dataloader.lidar_rays import lidar_diagnostic_split, load_lidar_rays
from src.dataloader.pose_inputs import camera_table
from src.dataloader.reader_easycolor import manifest_image
from src.lidar_geometry import EpochRaySampler,GeometryRayField,geometry_loss,scan_plane_labels
from src.corner_ray_pose import SH0RayField
from src.lidar_pose_ba import ray_surfaces
from src.lidar_evaluation import lidar_normals
from src.shared_svraster_eval import bgr8, write_image
from src.image_panels import panel
from src.pure_geometry_helpers import supported_cells,probe_transforms,geometry_mask,LiDARCellSupport,supported_normal_consistency,return_band
from src.pure_geometry_regularizers import ray_distortion,density_tv
from src.aggregated_surface_normals import cached_surface_normals,cached_surface_targets,cached_surface_patches
from src.progressive_geometry import ResolutionSurfaceSupport,shared_faces,balance_selection,project_surface_faces,interface_loss
from src.surface_geometry_constraints import patch_geometry_loss,face_patch_samples,FaceCycleSampler,hanging_node_constraints,HangingNodeBindings
from src.surface_field_regularization import SurfaceFieldSamples,tangential_density_loss,scheduled_density_lr
from src.lidar_echo_confidence import cached_echo_confidence,ScanBeamEvidence,confidence_prune_mask,prune_preserving_adam
from src.geometry_schedule import phase_settings,phase_name
from src.checkpoint_retention import retain_checkpoints
from src.normal_visualization import display_surface, range_bgr, rendered_normal_rgb, median_normal_rgb


def save(path,value):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temp.replace(path)


def freeze_appearance(model):
    for name in ('_sh0','_shs','_subdiv_p'):getattr(model,name).requires_grad_(False)
    model.active_sh_degree=0


class TopologyBudgetExceeded(ValueError):
    pass


@torch.no_grad()
def initialize(model,rays,level,limit,*,bounds=None):
    center,extent,cells=supported_cells(rays.origins,rays.directions,rays.ranges,level,bounds=bounds)
    if len(cells)>limit:raise TopologyBudgetExceeded(f'Initial LiDAR topology requires {len(cells)} cells (limit {limit})')
    model.scene_center=torch.tensor(center,dtype=torch.float32,device='cuda')
    model.scene_extent=torch.tensor(extent,dtype=torch.float32,device='cuda')
    model.inside_extent=model.scene_extent.clone()
    model.octlevel=torch.full((len(cells),1),level,dtype=torch.int8,device='cuda')
    paths=svraster_cuda.utils.ijk_2_octpath(torch.from_numpy(cells).cuda(),model.octlevel)
    model.octpath=paths.sort(dim=0).values.contiguous()
    model.vox_center,model.vox_size=octree_utils.octpath_decoding(model.octpath,model.octlevel,model.scene_center,model.scene_extent)
    model.grid_pts_key,model.vox_key=octree_utils.build_grid_pts_link(model.octpath,model.octlevel)
    model._geo_grid_pts=torch.full((model.num_grid_pts,1),-6.,device='cuda').requires_grad_()
    model._sh0=torch.zeros((model.num_voxels,3),device='cuda')
    model._shs=torch.zeros((model.num_voxels,15,3),device='cuda')
    model._subdiv_p=torch.ones((model.num_voxels,1),device='cuda')
    model.subdiv_meta=torch.zeros_like(model._subdiv_p)
    model.bg_color=torch.zeros(3,device='cuda')
    freeze_appearance(model)


@torch.no_grad()
def refine(model,hits,limit,support=None,interfaces=None):
    field=GeometryRayField(model);counts=torch.zeros(model.num_voxels,dtype=torch.long,device='cuda')
    for points in hits.split(131072):
        ids=field.lookup(points);counts+=torch.bincount(ids[ids>=0],minlength=model.num_voxels)
    mask=counts>0;capacity=max(0,(limit-model.num_voxels)//7);diagnostics={}
    if isinstance(support,ResolutionSurfaceSupport):
        c=model.vox_center.cpu().numpy();level=model.octlevel.cpu().numpy().reshape(-1);s=model.vox_size.cpu().numpy().reshape(-1)
        data=support.describe(c,level)
        noise_ok=.5*s>=np.maximum(.029,2*data['sigma'])
        first=(level==support.initial_level)&(counts.cpu().numpy()>0)
        eligible=(first|data['sheet'])&~data['free']&noise_ok
        score=counts.cpu().numpy().astype(float)+.25*data['confidence']
        selected=np.zeros(len(c),bool);chosen=np.flatnonzero(eligible)
        chosen=chosen[np.argsort(-score[chosen],kind='stable')[:capacity]];selected[chosen]=True
        before_balance=int(selected.sum())
        selected=balance_selection(selected,interfaces.left,interfaces.right,level)
        mask=torch.from_numpy(selected).cuda()
        diagnostics=dict(eligible=int(eligible.sum()),noise_limited=int((~noise_ok).sum()),
            balanced_removed=before_balance-int(selected.sum()),balance='Existing face neighbors remain2:1')
    if int(mask.sum())>capacity:
        chosen=counts.argsort(descending=True)[:capacity];mask.zero_();mask[chosen]=counts[chosen]>0
    before=model.num_voxels
    if mask.any():model.subdividing(mask,save_gpu=True)
    freeze_appearance(model)
    return dict(before=before,after=model.num_voxels,subdivided=int(mask.sum()),criterion='Training LiDAR support; native trilinear subdivision',**diagnostics)


@torch.no_grad()
def prune_support(model,support):
    keep=support.keep(model.vox_center.cpu().numpy(),model.octlevel.cpu().numpy())
    if not keep.any():raise ValueError('Support pruning would remove all cells')
    before=model.num_voxels
    if not keep.all():model.pruning(torch.from_numpy(~keep).cuda())
    freeze_appearance(model)
    return dict(before=before,after=model.num_voxels,removed=int((~keep).sum()),margin_m=support.margin,
        rule='Direct training hits or resolution-aware surface support with measured free-space rejection' if isinstance(support,ResolutionSurfaceSupport) else 'Cell intersects training-return metric L-infinity neighborhood; no heldout support',
        **getattr(support,'last_report',{}))


class SurfaceInterfaces:
    """Cached topology and near-surface face samples, rebuilt only on adaptation."""
    def __init__(self,model,support,mode='point'):
        field=GeometryRayField(model);c=model.vox_center.cpu().numpy();s=model.vox_size.cpu().numpy().reshape(-1);levels=model.octlevel.cpu().numpy().reshape(-1)
        low=model.scene_min.cpu().numpy();high=low+float(model.scene_extent)
        def lookup(q):
            valid=((q>low)&(q<high)).all(1);ids=np.full(len(q),-1,np.int64)
            ids[valid]=field.lookup(torch.from_numpy(q[valid].astype(np.float32)).cuda()).cpu().numpy();return ids
        self.left,self.right,axis,point=shared_faces(c,s,levels,lookup)
        self.axes=axis;self.mode=mode;self.levels=levels
        sampler=face_patch_samples if mode=='patch' else project_surface_faces
        left,right,point,weight=sampler(self.left,self.right,axis,point,c,s,support)
        self.report=dict(face_pairs=len(self.left),surface_pairs=len(left),coarse_fine_surface_pairs=int((levels[left]!=levels[right]).sum()))
        self.indices=[torch.from_numpy(x).cuda() for x in (left,right)]
        self.points=torch.from_numpy(point.astype(np.float32)).cuda();self.weights=torch.from_numpy(weight.astype(np.float32)).cuda()
        self.keys=model.vox_key.long();self.minimum=model.vox_center-.5*model.vox_size;self.size=model.vox_size
        self.sampler=FaceCycleSampler(len(point),self.points.device) if len(point) and mode=='patch' else None

    def loss(self,model,batch,generator):
        n=len(self.points)
        if not n:
            zero=model._geo_grid_pts.sum()*0;return zero,zero,0
        ids=self.sampler.sample(batch) if self.sampler else torch.randint(n,(min(batch,n),),device='cuda',generator=generator)
        return interface_loss(model._geo_grid_pts,self.keys,self.minimum,self.size,
            self.indices[0][ids],self.indices[1][ids],self.points[ids],self.weights[ids])


@torch.no_grad()
def probes(rays,size,scales=None):
    cameras=[];truth=[]
    pyramid={s:([],[]) for s in (scales or [])}
    def measurement(q,resolution):
        uv=torch.floor(q[:,:2]/q[:,2:].clamp_min(.001)*(resolution/2)+resolution/2).long()
        valid=(q[:,2]>.5)&(uv>=0).all(1)&(uv<resolution).all(1)
        depth=torch.full((resolution*resolution,),float('inf'),device='cuda')
        depth.scatter_reduce_(0,uv[valid,1]*resolution+uv[valid,0],q[valid,2],reduce='amin',include_self=True)
        return -F.max_pool2d(-depth.reshape(1,1,resolution,resolution),3,1,1)[0,0]
    scans=np.unique(rays.ray_scan_ids);scans=scans[np.linspace(0,len(scans)-1,min(16,len(scans)),dtype=int)]
    for scan in scans:
        ids=np.flatnonzero(rays.ray_scan_ids==scan);origin=rays.origins[ids[0]]
        hits=torch.from_numpy(rays.origins[ids]+rays.directions[ids]*rays.ranges[ids,None]).cuda()
        for pose in probe_transforms(origin):
            camera=MiniCam(pose,np.pi/2,np.pi/2,size,size)
            q=hits@camera.w2c[:3,:3].T+camera.w2c[:3,3]
            # Conservative 3x3 measurement footprint. No rendered target depths.
            depth=measurement(q,size)
            if torch.isfinite(depth).sum()<64:continue
            cameras.append(camera);truth.append(depth)
            for scale,(small_cameras,small_truth) in pyramid.items():
                resolution=round(size*scale)
                small_cameras.append(camera if resolution==size else MiniCam(pose,np.pi/2,np.pi/2,resolution,resolution))
                small_truth.append(depth if resolution==size else measurement(q,resolution))
    if not cameras:raise ValueError('No LiDAR-supported geometry probes')
    return (cameras,truth,pyramid) if scales is not None else (cameras,truth)


def normal_package(package,mask):
    result=dict(package)
    result['raw_T']=torch.where(mask,package['raw_T'],1.)
    result['raw_depth']=torch.where(mask,package['raw_depth'],0.)
    result['raw_normal']=torch.where(mask,package['raw_normal'],0.)
    return result


@torch.no_grad()
def preview_cameras(meta,path):
    poses=camera_table(path,meta['frames']);width,height=meta['image_size'];k=np.asarray(meta['intrinsics'])
    from src.initial_voxel_preview import preview_frames
    ids=preview_frames(len(poses))
    cameras=[];images=[]
    for frame in ids:
        camera=MiniCam(np.linalg.inv(poses[frame]).astype(np.float32),2*np.arctan(width/(2*k[0,0])),2*np.arctan(height/(2*k[1,1])),width,height,
            cx_p=(k[0,2]+.5)/width,cy_p=(k[1,2]+.5)/height)
        image=manifest_image(meta,frame)
        cameras.append(camera);images.append(image)
    return ids,cameras,images


@torch.no_grad()
def preview(model,frames,cameras,images,path,step,tree=None):
    panels=[];diagnostics=[]
    if step == 0:
        from src.initial_voxel_preview import initial_voxel_panel
        centers = model.vox_center.detach().cpu().numpy()
        sizes = model.vox_size.detach().cpu().numpy()
    for frame,camera,image in zip(frames,cameras,images):
        package=model.render(camera,ss=1.,color_mode='sh0',output_depth=True,output_normal=True,output_T=True)
        depth=package['depth'][2]
        distance,valid=display_surface(camera,depth,(depth>.5)&(package['T'][0]<.5))
        if step == 0:
            intrinsics = (camera.image_width / (2 * camera.tanfovx), camera.image_height / (2 * camera.tanfovy),
                          camera.cx - .5, camera.cy - .5)
            panels.append(initial_voxel_panel(int(frame), image, centers, sizes, camera.c2w.cpu().numpy(), intrinsics))
        else:
            color=range_bgr(distance,valid)
            normal=rendered_normal_rgb(camera,package,valid)
            derived=median_normal_rgb(camera,package,valid)
            panels.append(panel(int(frame),[image,color,bgr8(normal),bgr8(derived)],['RGB reference only','Median range <=30m','Density normal','Median-depth normal']))
        if tree is not None:
            diagnostic_mask=torch.isfinite(depth)&(depth>.5)&(depth<30)&(package['T'][0]<.5)
            n,labels,stats,_=cv2.connectedComponentsWithStats(diagnostic_mask.cpu().numpy().astype(np.uint8),8)
            largest=1+np.argmax(stats[1:,cv2.CC_STAT_AREA]) if n>1 else -1
            components=[i for i in range(1,n) if i!=largest and stats[i,cv2.CC_STAT_AREA]>=4 and
                stats[i,cv2.CC_STAT_TOP]+stats[i,cv2.CC_STAT_HEIGHT]<valid.shape[0]]
            mask=torch.from_numpy(np.isin(labels,components)).to(depth.device)
            points=camera.depth2pts(depth).permute(1,2,0)[mask].cpu().numpy()
            distance=tree.query(points,workers=4)[0] if len(points) else np.empty(0)
            diagnostics.append(dict(frame=int(frame),components=len(components),pixels=len(points),
                farther_than15cm_pixels=int((distance>.15).sum()),
                median_training_return_distance_m=float(np.median(distance)) if len(distance) else None))
    write_image(path/f'{step:06d}.png',np.vstack(panels))
    return dict(step=step,views=diagnostics,components=sum(x['components'] for x in diagnostics),
        pixels=sum(x['pixels'] for x in diagnostics),farther_than15cm_pixels=sum(x['farther_than15cm_pixels'] for x in diagnostics),
        scope='Disconnected2D preview components >=4pixels excluding largest/bottom-touching region; not3D component truth')


@torch.no_grad()
def evaluate(model,measured,normals,normal_valid,step):
    depth,normal,support=ray_surfaces(SH0RayField(model,near=.02,far=40.),measured.origins,measured.directions)
    error=abs(depth-measured.ranges);good=support&normal_valid
    angle=np.rad2deg(np.arccos(abs((normal*normals).sum(1)).clip(0,1)))
    report=dict(step=step,rays=len(depth),scans=len(measured.scan_names),supported=int(support.sum()),coverage=float(support.mean()),
        median_range_error_m=float(np.median(error[support])) if support.any() else None,
        p90_range_error_m=float(np.quantile(error[support],.9)) if support.any() else None,
        median_normal_error_deg=float(np.median(angle[good])) if good.any() else None,
        rays_within5cm=float((support&(error<.05)).mean()),rays_within10cm=float((support&(error<.10)).mean()))
    package=GeometryRayField(model,far=40.).integrate(torch.from_numpy(measured.origins).cuda(),torch.from_numpy(measured.directions).cuda())
    opaque=(package['intersected']&(package['mass']>.8)).cpu().numpy()
    report['opaque_return_coverage']=float(opaque.mean())
    report['opaque_median_range_error_m']=float(np.median(error[opaque])) if opaque.any() else None
    report['opaque_rays_within5cm']=float((opaque&(error<.05)).mean())
    report['opaque_rays_within10cm']=float((opaque&(error<.10)).mean())
    report['coverage_rule']='Reliable surface: opacity>.8, concentrated depth, incidence cosine>.25 and density gradient>.05. Opaque coverage omits concentration/incidence filters.'
    arrays=dict(depth=depth,normal=normal,support=support,ranges=measured.ranges,truth_normals=normals,truth_normal_valid=normal_valid)
    arrays['opaque']=opaque
    return report,arrays


def setup_surface_targets(model,train,world,training_tree,reliable,a,root,echo):
    field_targets=None;patch_targets=None
    if a.get('surface_field_weight',0.):
        patches,report=cached_surface_patches(world.cpu().numpy(),train.ray_scan_ids,
            Path(__file__).resolve().parents[1]/'.cache/lidar_surface_labels',radius=a['surface_radius'],spacing=a['surface_spacing'])
        if echo is not None:
            _,ids=training_tree.query(patches['anchors'],workers=4)
            # MLS patches already have independent multi-scan confidence.
            # Revoke explicit conflicts without double-penalizing sparse hits.
            patches['confidence']=patches['confidence']*np.where(echo['disputed'][ids],.05,1.)
        field_targets=SurfaceFieldSamples(patches,world.device,radius=a['surface_field_radius'],tube=float(model.vox_size.min())*.5)
        save(root/'surface_field_targets.json',dict(source=report['cache'],patches=len(field_targets.anchors),
            tangential_radius_m=field_targets.radius,tube_half_width_m=field_targets.tube,
            source_scope='Training-only quadratic MLS; spatially uniform anchors,confidence>.1; no validation or images'))
        del patches
    if a.get('patch_position_weight',0.) or a.get('patch_normal_weight',0.):
        n,w,p,patch_report=cached_surface_targets(world.cpu().numpy(),train.ray_scan_ids,
            Path(__file__).resolve().parents[1]/'.cache/lidar_surface_labels',radius=a['surface_radius'],spacing=a['surface_spacing'])
        w=w.copy();w[abs((n*train.directions).sum(1))<=.3]=0
        if echo is not None:w*=np.where(echo['disputed'],.05,1.)
        patch_targets=[torch.from_numpy(x).cuda() for x in (p,n,w)]
        save(root/'patch_targets.json',dict(patch_report,reliable_after_incidence=int((w>.05).sum()),
            additional_normal_targets=int(((w>.05)&~reliable.cpu().numpy()).sum()),legacy_planes_preserved=True))
    return field_targets,patch_targets


def setup_bindings(model,support,a):
    if not a.get('bind_hanging_nodes'):return None,None,None
    interfaces=SurfaceInterfaces(model,support,a.get('face_mode','point'))
    layers=hanging_node_constraints(model.vox_center.cpu().numpy(),model.vox_size.cpu().numpy(),
        model.octlevel.cpu().numpy(),model.vox_key.cpu().numpy(),interfaces.left,interfaces.right,interfaces.axes)
    bindings=HangingNodeBindings(layers,model._geo_grid_pts.device)
    before=model._geo_grid_pts.detach().clone();bindings.project(model._geo_grid_pts)
    report=dict(vertices=bindings.count,layers=len(layers),
        initial_density_change_max=float((before-model._geo_grid_pts).abs().max()),
        initial_density_change_mean=float((before-model._geo_grid_pts).abs().mean()))
    del before
    return bindings,interfaces,report


def main():
    root=Path(sys.argv[1]);record=json.loads((root/'run.json').read_text());settings=record['settings'];a=phase_settings(settings,settings.get('resume_step') or 0);meta=json.loads((root/'input_manifest.json').read_text())
    started=perf_counter();torch.manual_seed(3721);np.random.seed(3721);torch.set_num_threads(2)
    start_step=a.get('resume_step') or 0
    phase_start=start_step;stage=phase_name(settings,start_step)
    schedule=dict(profile=settings.get('profile','experimental'),stabilize_at=settings.get('stabilize_at'),stages=[dict(name=stage,completed_step=start_step,frozen=bool(a.get('freeze_topology')))])
    if a.get('resume_run'):cfg.merge_from_file(str(Path(a['resume_run'])/'geosvr/config.yaml'))
    model_dir=root/'geosvr';model_dir.mkdir();(root/'mid').mkdir();(root/'comparison').mkdir()
    cfg.model.model_path=str(model_dir);cfg.model.vox_geo_mode='triinterp3';cfg.model.outside_level=0;cfg.model.ss=1.;cfg.model.black_background=True
    for key in cfg.regularizer:
        if key.startswith('lambda_'):cfg.regularizer[key]=0.
    cfg.auto_exposure.enable=False
    (model_dir/'config.yaml').write_text(cfg.dump())
    train=load_lidar_rays(meta,None,max_scans=a['max_train_scans'],seed=3721)
    diagnostic_split = lidar_diagnostic_split(meta)
    test=load_lidar_rays(meta,a['evaluation_rays'],split=diagnostic_split,max_scans=32,seed=1289,
                         scan_names=train.scan_names if diagnostic_split == 'train' else None)
    overlap = len(set(train.scan_names).intersection(test.scan_names))
    assert overlap == (len(test.scan_names) if diagnostic_split == 'train' else 0)
    truth_normals,truth_valid=lidar_normals(meta,test)
    origins,directions,ranges=[torch.from_numpy(x).cuda() for x in (train.origins,train.directions,train.ranges)]
    world=origins+directions*ranges[:,None]
    training_tree=cKDTree(world.cpu().numpy())
    targets=directions;reliable=torch.zeros(len(ranges),dtype=torch.bool,device='cuda');plane_report=None;normal_confidence=None
    if a['lidar_normal_weight']:
        if a.get('normal_source','scan-plane')=='aggregate-surface':
            normal_values,weights,plane_report=cached_surface_normals(world.cpu().numpy(),train.ray_scan_ids,
                Path(__file__).resolve().parents[1]/'.cache/lidar_surface_labels',radius=a['surface_radius'],spacing=a['surface_spacing'])
            valid=weights>.05
            normal_confidence=torch.from_numpy(weights).cuda()
        else:
            signature=hashlib.sha256(world.cpu().numpy().tobytes()+train.ray_scan_ids.tobytes()).hexdigest()
            cache=Path(__file__).resolve().parents[1]/'.cache/lidar_plane_labels'/f'{signature}.npz';cache.parent.mkdir(parents=True,exist_ok=True)
            if cache.exists():
                labels=dict(np.load(cache));normal_values=labels['normals'];valid=labels['valid']
                plane_report=json.loads(str(labels['report']))
            else:
                normal_values,valid,plane_report=scan_plane_labels(world.cpu().numpy(),train.ray_scan_ids)
                np.savez_compressed(cache,normals=normal_values,valid=valid,report=json.dumps(plane_report))
        valid=valid&(abs((normal_values*train.directions).sum(1))>.3)
        plane_report=dict(plane_report,reliable_after_incidence=int(valid.sum()))
        targets=torch.from_numpy(normal_values).cuda();reliable=torch.from_numpy(valid).cuda()
        print('RELIABLE NORMALS',int(reliable.sum()),flush=True)
    model=SparseVoxelModel(cfg.model);model.n_samp_per_vox=3
    if a.get('resume_run'):
        model.model_path=str(Path(a['resume_run'])/'geosvr');model.load_iteration(start_step)
        freeze_appearance(model);model.optimizer_init(cfg.optimizer);model.optimizer_load_iteration(start_step)
        model.model_path=str(model_dir)
    else:
        initialize(model,train,a['initial_level'],a['max_voxels']);model.optimizer_init(cfg.optimizer)
    patch_targets=None
    field_targets=None
    echo=None;echo_weights=None;echo_pruning=None
    if a.get('echo_confidence'):
        n,w,p,_=cached_surface_targets(world.cpu().numpy(),train.ray_scan_ids,
            Path(__file__).resolve().parents[1]/'.cache/lidar_surface_labels',radius=a['surface_radius'],spacing=a['surface_spacing'])
        print('BUILD ECHO EVIDENCE from training scans only',flush=True)
        echo,echo_report=cached_echo_confidence(world.cpu().numpy(),train.origins,train.directions,train.ranges,
            train.ray_scan_ids,p,n,w,Path(__file__).resolve().parents[1]/'.cache/lidar_echo_confidence')
        echo_weights=torch.from_numpy(echo['weights']).cuda();save(root/'echo_confidence.json',echo_report)
        bad=np.flatnonzero(echo['disputed'])
        np.savez_compressed(root/'echo_conflicts.npz',indices=bad,points=world[torch.from_numpy(bad).cuda()].cpu().numpy(),
            free_votes=echo['free_votes'][bad],repeats=echo['repeats'][bad],weights=echo['weights'][bad])
        print('ECHO EVIDENCE',echo_report,flush=True)
    field_targets,patch_targets=setup_surface_targets(model,train,world,training_tree,reliable,a,root,echo)
    scales=sorted(set(a.get('probe_scales',[1.])))
    views,reference_depth,pyramid=probes(train,a['probe_size'],scales)
    support=LiDARCellSupport(world.cpu().numpy(),model.scene_min.cpu().numpy(),float(model.scene_extent),a['support_margin']) if a['prune_every'] else None
    if a.get('support_mode','hit')=='surface':
        guide,quality,_=cached_surface_normals(world.cpu().numpy(),train.ray_scan_ids,
            Path(__file__).resolve().parents[1]/'.cache/lidar_surface_labels',radius=a['surface_radius'],spacing=a['surface_spacing'])
        if a['lidar_normal_weight']:
            reliable_cpu=reliable.cpu().numpy();guide[reliable_cpu]=targets[reliable].cpu().numpy();quality[reliable_cpu]=1.
        if echo is not None:quality*=np.where(echo['disputed'],.05,1.)
        support=ResolutionSurfaceSupport(world.cpu().numpy(),train.origins,train.ray_scan_ids,guide,quality,
            model.scene_min.cpu().numpy(),float(model.scene_extent))
        support.initial_level=a['initial_level']
    if (a.get('face_normal_weight',0.) or a.get('face_density_weight',0.)) and not isinstance(support,ResolutionSurfaceSupport):
        raise ValueError('Shared-face losses require support-mode surface')
    if a.get('echo_prune'):
        evidence=ScanBeamEvidence(train.origins,train.directions,train.ranges,train.ray_scan_ids)
        remove,echo_pruning=confidence_prune_mask(world.cpu().numpy(),echo['disputed'],
            model.vox_center.cpu().numpy(),model.octlevel.cpu().numpy(),support,evidence)
        removed_centers=model.vox_center[torch.from_numpy(remove).cuda()].cpu().numpy()
        removed_levels=model.octlevel[torch.from_numpy(remove).cuda()].cpu().numpy()
        echo_pruning.update(before=model.num_voxels,**prune_preserving_adam(model,remove),step=start_step)
        freeze_appearance(model);echo_pruning['after']=model.num_voxels
        save(root/'echo_pruning.json',echo_pruning);print('ECHO PRUNING',echo_pruning,flush=True)
        np.savez_compressed(root/'echo_pruned_cells.npz',removed_indices=np.flatnonzero(remove),centers=removed_centers,levels=removed_levels)
    frames,cameras,images=preview_cameras(meta,record['preview_pose'])
    field=GeometryRayField(model,far=40.);sampler=EpochRaySampler(len(ranges));rng=np.random.default_rng(7103)
    scale_rng=np.random.default_rng(7104)
    face_rng=torch.Generator(device='cuda').manual_seed(7105);interfaces=None
    refinement_steps=a.get('refine_steps') or ([a['refine_at']] if a['refine_at'] else [])
    if a.get('freeze_topology'):refinement_steps=[]
    record=json.loads((root/'run.json').read_text())
    if echo_pruning is not None:record['echo_pruning']=echo_pruning
    bindings=None
    bindings,interfaces,binding_report=setup_bindings(model,support,a)
    if binding_report is not None:record['hanging_bindings']=binding_report
    record['topology_sha256']=hashlib.sha256(model.octpath.cpu().numpy().tobytes()+model.octlevel.cpu().numpy().tobytes()).hexdigest()
    record['initial_topology_sha256']=record['topology_sha256']
    record['geometry_schedule']=schedule
    save(root/'geometry_schedule.json',schedule)
    record.update(training_data=dict(scans=len(train.scan_names),rays=len(ranges),heldout_scans=len(test.scan_names)-overlap,heldout_overlap=0,
        diagnostic_split=diagnostic_split,diagnostic_scans=len(test.scan_names),diagnostic_training_overlap=overlap),
        geometry_probes=dict(count=len(views),size=a['probe_size'],source='Fixed training-LiDAR origins, six world-axis directions; no image cameras'),
        optional_regularizers=dict(probe_scales=scales,distortion_weight=a.get('distortion_weight',0.),tv_weight=a.get('tv_weight',0.),
            from_step=a.get('new_reg_from',2000),fine_lr_scale=a.get('fine_lr_scale',1.)),
        progressive=dict(boundaries=refinement_steps,support_mode=a.get('support_mode','hit'),
            face_normal_weight=a.get('face_normal_weight',0.),face_density_weight=a.get('face_density_weight',0.)),
        initial_voxels=model.num_voxels,initial_cell_size_m=float(model.scene_extent/2**a['initial_level']),
        lidar_normal_labels=plane_report,
        regularizers=dict(normal='GeoSVR depth-normal equation, original depth stencil, LiDAR-supported loss mask',rectification='Native CUDA lambda_ascending<0; no RGB concentration',
            normal_weight=a['normal_weight'],normal_tolerance_deg=a['normal_tolerance_deg'],rectify_weight=a['rectify_weight'],range_weight=1.,half_band_m=a['half_band'],final_half_band_m=a['final_half_band'],monocular=False,ncc=False))
    save(root/'run.json',record);print(record['training_data'],flush=True)
    floating_history=[preview(model,frames,cameras,images,root/'mid',start_step,training_tree)];model.save_iteration(start_step)
    history=[];initial,_=evaluate(model,test,truth_normals,truth_valid,start_step);history.append(initial)
    gradient_checked=False;probe_order=rng.permutation(len(views));probe_cursor=0
    initial_density_lr=next(group['lr'] for group in model.optimizer.param_groups if group['name']=='_geo_grid_pts')
    updates_started=perf_counter()
    for step in range(start_step+1,a['steps']+1):
        if stage=='bootstrap' and step-1==settings.get('stabilize_at'):
            a=phase_settings(settings,step-1);stage='stable';phase_start=step-1
            refinement_steps=[];interfaces=None;bindings=None
            field_targets,patch_targets=setup_surface_targets(model,train,world,training_tree,reliable,a,root,echo)
            bindings,interfaces,binding_report=setup_bindings(model,support,a)
            if binding_report is not None:record['hanging_bindings']=binding_report
            field=GeometryRayField(model,far=40.);sampler=EpochRaySampler(len(ranges))
            rng=np.random.default_rng(7103);scale_rng=np.random.default_rng(7104)
            face_rng=torch.Generator(device='cuda').manual_seed(7105)
            probe_order=rng.permutation(len(views));probe_cursor=0
            initial_density_lr=next(group['lr'] for group in model.optimizer.param_groups if group['name']=='_geo_grid_pts')
            schedule['stages'].append(dict(name=stage,completed_step=phase_start,frozen=True,initial_density_lr=initial_density_lr))
            record['geometry_schedule']=schedule;save(root/'geometry_schedule.json',schedule);save(root/'run.json',record)
            print('GEOMETRY PHASE',schedule['stages'][-1],flush=True)
        if a.get('density_lr_final_scale',1.)<1:
            for group in model.optimizer.param_groups:
                if group['name']=='_geo_grid_pts':group['lr']=scheduled_density_lr(initial_density_lr,a['density_lr_final_scale'],step,phase_start,a['steps'])
        if step-1 in refinement_steps:
            if isinstance(support,ResolutionSurfaceSupport) and interfaces is None:interfaces=SurfaceInterfaces(model,support)
            change=refine(model,world,a['max_voxels'],support,interfaces);field=GeometryRayField(model,far=40.);interfaces=None
            for group in model.optimizer.param_groups:
                if group['name']=='_geo_grid_pts':group['lr']*=a.get('fine_lr_scale',1.) if step-1==refinement_steps[0] else a.get('later_lr_scale',.5)
            print('SUBDIVISION',change,flush=True);record['subdivision']=dict(step=step,**change);save(root/'run.json',record)
            record.setdefault('subdivisions',[]).append(dict(step=step,**change));save(root/'run.json',record)
            with (root/'adaptation.jsonl').open('a') as stream:stream.write(json.dumps(dict(step=step,event='subdivide',**change))+'\n')
        band=return_band(step,a)
        new_ramp=max(0.,min(1.,(step-a.get('new_reg_from',2000))/max(1,a['warmup'])))
        use_distribution=bool(new_ramp and a.get('distortion_weight',0.))
        ids=sampler.sample(a['batch']);package=field.integrate(origins[ids],directions[ids],ranges[ids],band,distribution=use_distribution)
        normal_ramp=max(0.,min(1.,(step-a['warmup'])/max(1,a['warmup'])))
        loss,metrics=geometry_loss(package,ranges[ids],targets[ids],reliable[ids],band,a['lidar_normal_weight']*normal_ramp,
            normal_confidence=normal_confidence[ids] if normal_confidence is not None else None,
            ray_confidence=echo_weights[ids] if echo_weights is not None else None)
        if echo_weights is not None:
            metrics.update(echo_mean_weight=float(echo_weights[ids].mean()),echo_low_weight_samples=int((echo_weights[ids]<.1).sum()),
                echo_effective_samples=float(echo_weights[ids].sum()))
        if patch_targets is not None:
            p,n,w=[x[ids] for x in patch_targets]
            metric,angular,count,normal_count=patch_geometry_loss(package,origins[ids],directions[ids],ranges[ids],p,n,w,reliable[ids])
            # A short activation ramp avoids a discontinuous new objective at resume.
            patch_ramp=min(1.,(step-phase_start)/max(1,a['warmup']))
            loss=loss+patch_ramp*(a['patch_position_weight']*metric+a['patch_normal_weight']*angular)
            metrics.update(patch_position_loss=float(metric.detach()),patch_normal_loss=float(angular.detach()),
                patch_position_samples=count,patch_normal_samples=normal_count,patch_ramp=patch_ramp)
        if use_distribution:
            term,count=ray_distortion(package,ranges[ids]);loss=loss+a['distortion_weight']*new_ramp*term
            metrics.update(distortion_loss_m=float(term.detach()),distortion_rays=count)
        metrics['half_band_m']=band
        model.optimizer.zero_grad(set_to_none=True);loss.backward();del loss,package
        ramp=max(0.,min(1.,(step-a['warmup'])/max(1,a['warmup'])))
        metrics.update(depth_normal_loss=0.,normal_pixels=0,regularizer_ramp=ramp)
        if ramp and step%a['regularize_every']==0:
            if probe_cursor==len(views):probe_order=rng.permutation(len(views));probe_cursor=0
            idx=int(probe_order[probe_cursor]);probe_cursor+=1
            scale=float(scale_rng.choice(scales)) if step>a.get('new_reg_from',2000) and len(scales)>1 else 1.
            probe,target=(pyramid[scale][0][idx],pyramid[scale][1][idx]) if scale in pyramid else (views[idx],reference_depth[idx])
            render=model.render(probe,ss=1.,color_mode='sh0',output_depth=True,output_normal=True,output_T=True,
                lambda_R_concen=0.,lambda_ascending=-a['rectify_weight']*ramp*a['regularize_every'],lambda_dist=0.,lambda_scaling_penalty=0.)
            mask=geometry_mask(render['depth'][2],1-render['T'][0],target)
            term,effective_pixels=supported_normal_consistency(probe,render,mask,a['normal_tolerance_deg'],a['normal_reduction'])
            (a['normal_weight']*a['regularize_every']*ramp*term+render['raw_depth'][0].sum()*0).backward()
            metrics.update(depth_normal_loss=float(term.detach()),normal_pixels=int(mask.sum()),normal_effective_pixels=effective_pixels,probe_scale=scale)
            del render,term
        if new_ramp and a.get('tv_weight',0.):
            term,mean=density_tv(model._geo_grid_pts,model.vox_key)
            (a['tv_weight']*new_ramp*term).backward();metrics['density_tv_mean']=float(mean)
        if field_targets is not None and step%a['regularize_every']==0:
            points,normals,weights=field_targets.sample(a['surface_field_batch'])
            leaves=field.lookup(points)
            low=points.new_tensor(field.root_min)
            leaves=torch.where(((points>low)&(points<low+field.extent)).all(1),leaves,-1)
            term,count,inside=tangential_density_loss(model._geo_grid_pts,field.keys,field.minimum,field.size,leaves,points,normals,weights)
            field_ramp=min(1.,(step-phase_start)/max(1,a['warmup']))
            (a['surface_field_weight']*a['regularize_every']*field_ramp*term).backward()
            metrics.update(surface_field_loss=float(term.detach()),surface_field_samples=count,surface_field_inside=inside,
                surface_field_queries=len(points),surface_field_ramp=field_ramp)
        if new_ramp and step%a['regularize_every']==0 and (a.get('face_normal_weight',0.) or a.get('face_density_weight',0.)):
            if interfaces is None:
                interfaces=SurfaceInterfaces(model,support,a.get('face_mode','point'));print('SURFACE INTERFACES',step,interfaces.report,flush=True)
            seam,normal,count=interfaces.loss(model,a.get('face_batch',4096),face_rng)
            (new_ramp*a['regularize_every']*(a['face_density_weight']*seam+a['face_normal_weight']*normal)).backward()
            metrics.update(face_density_loss=float(seam.detach()),face_normal_loss=float(normal.detach()),face_normal_samples=count,**interfaces.report)
        if bindings is not None:bindings.backward(model._geo_grid_pts)
        metrics['density_lr']=next(group['lr'] for group in model.optimizer.param_groups if group['name']=='_geo_grid_pts')
        if step==1 or step%100==0:
            grad=model._geo_grid_pts.grad
            if grad is None or not torch.isfinite(grad).all():raise FloatingPointError(f'Invalid density gradient at{step}')
            if not gradient_checked:
                assert grad.abs().max()>0
                assert model._sh0.grad is None and model._shs.grad is None
                gradient_checked=True;save(root/'gradient_check.json',dict(status='passed',density_gradient_max=float(grad.abs().max()),sh_gradients=False,pose_variables=False))
        model.optimizer.step()
        if bindings is not None:bindings.project(model._geo_grid_pts)
        if support is not None and a['prune_every'] and not a.get('freeze_topology') and step%a['prune_every']==0:
            change=prune_support(model,support);field=GeometryRayField(model,far=40.)
            if change['removed']:interfaces=None
            with (root/'adaptation.jsonl').open('a') as stream:stream.write(json.dumps(dict(step=step,**change))+'\n')
            print('PRUNING',step,change,flush=True)
        if step==1 or step%100==0:
            row=dict(step=step,phase=stage,seconds=perf_counter()-started,voxels=model.num_voxels,visited=sampler.visits,**metrics)
            with (root/'training.jsonl').open('a') as stream:stream.write(json.dumps(row,allow_nan=False)+'\n')
            print(row,flush=True)
        if step%a['preview_every']==0 or step==a['steps'] or step in a.get('preview_steps',[]):
            assert model._sh0.grad is None and model._shs.grad is None and torch.count_nonzero(model._sh0)==0 and torch.count_nonzero(model._shs)==0
            floating_history.append(preview(model,frames,cameras,images,root/'mid',step,training_tree))
            save(root/'comparison/floating_history.json',floating_history)
            model.save_iteration(step);model.optimizer_save_iteration(step)
            retain_checkpoints(model_dir/'checkpoints',step,a.get('checkpoint_keep',0))
            result,arrays=evaluate(model,test,truth_normals,truth_valid,step);history.append(result)
            save(root/'comparison/metrics_history.json',history);print('EVALUATION',result,flush=True)
            if step==a['steps']:np.savez_compressed(root/'comparison/lidar_arrays.npz',**arrays)
            record.update(last_observed_iteration=step,seconds=perf_counter()-started);save(root/'run.json',record)
            level,count=torch.unique(model.octlevel,return_counts=True)
            record['voxel_levels']={str(int(k)):int(v) for k,v in zip(level,count)};save(root/'run.json',record)
    save(root/'evaluation.json',dict(final=history[-1],initial=history[0],history=history,
        lidar_scan_split=diagnostic_split,
        scope=f'LiDAR {diagnostic_split} scans under fixed input trajectory; sensor consistency'))
    record.update(status='complete',seconds=perf_counter()-started,final_voxels=model.num_voxels,appearance_unchanged=True,
        initialization_seconds=updates_started-started,optimization_seconds=perf_counter()-updates_started,optimizer_updates=a['steps']-start_step)
    record['topology_sha256']=hashlib.sha256(model.octpath.cpu().numpy().tobytes()+model.octlevel.cpu().numpy().tobytes()).hexdigest()
    record['cell_size_m']=dict(finest=float(model.vox_size.min()),coarsest=float(model.vox_size.max()))
    save(root/'run.json',record)


if __name__=='__main__':main()
