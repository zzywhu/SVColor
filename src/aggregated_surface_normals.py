"""Training-only multi-scan local quadratic surfaces and tangent normals.

Fit in metric neighborhoods of a spatially uniform anchor set, then evaluate
each return on its local quadratic patch. Radius, scan diversity and residual
tests keep distant returns and mixed/volumetric neighborhoods from becoming
confident targets. No images, heldout scans or learned fields enter this fit.
"""
import numpy as np
from scipy.spatial import cKDTree
import hashlib
import json
from pathlib import Path


VERSION='quadratic_mls_v1'


def cached_surface_normals(points,scan_ids,cache_root,*,radius=.20,spacing=.04):
    signature=hashlib.sha256(np.asarray(points,dtype=np.float32).tobytes()+np.asarray(scan_ids).tobytes()).hexdigest()
    settings=dict(version=VERSION,radius=radius,spacing=spacing,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    key=hashlib.sha256((signature+json.dumps(settings,sort_keys=True)).encode()).hexdigest()
    path=Path(cache_root)/f'{key}.npz';path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        with np.load(path) as value:return value['normals'],value['weights'],json.loads(str(value['report']))
    normals,weights,report,surface_points,patches=aggregated_surface_normals(points,scan_ids,radius=radius,spacing=spacing,return_patches=True)
    report.update(training_points_sha256=signature,settings=settings,cache=str(path))
    temporary=path.with_suffix('.tmp')
    with temporary.open('wb') as stream:np.savez_compressed(stream,normals=normals,weights=weights,surface_points=surface_points,report=json.dumps(report),
        **{'patch_'+k:v for k,v in patches.items()})
    temporary.replace(path)
    return normals,weights,report


def cached_surface_targets(points,scan_ids,cache_root,**kwargs):
    normals,weights,report=cached_surface_normals(points,scan_ids,cache_root,**kwargs)
    with np.load(report['cache']) as values:surface_points=values['surface_points']
    return normals,weights,surface_points,report


def cached_surface_patches(points,scan_ids,cache_root,**kwargs):
    _,_,report=cached_surface_normals(points,scan_ids,cache_root,**kwargs)
    with np.load(report['cache']) as values:patches={k[6:]:values[k] for k in values.files if k.startswith('patch_')}
    return patches,report


def aggregated_surface_normals(points,scan_ids,*,radius=.20,spacing=.04,neighbors=96,min_scans=3,chunk=1024,return_points=False,return_patches=False):
    points=np.asarray(points,dtype=np.float32);scan_ids=np.asarray(scan_ids)
    if points.ndim!=2 or points.shape[1]!=3 or len(points)!=len(scan_ids) or len(points)<12:
        raise ValueError('Expected matching nonempty3D training returns and scan IDs')
    if not np.isfinite(points).all() or min(radius,spacing)<=0 or neighbors<12 or min_scans<2:
        raise ValueError('Invalid local surface fit settings')
    _,anchor_ids=np.unique(np.floor(points/spacing).astype(np.int64),axis=0,return_index=True)
    anchors=points[anchor_ids];tree=cKDTree(points);k=min(neighbors,len(points));count=len(anchors)
    bases=np.zeros((count,3,3));coefficients=np.zeros((count,6));confidence=np.zeros(count)
    residuals=np.full(count,np.inf);diversity=np.zeros(count,dtype=int);support=np.zeros(count,dtype=int)
    for begin in range(0,count,chunk):
        end=min(count,begin+chunk);query=anchors[begin:end]
        distance,ids=tree.query(query,k=k,distance_upper_bound=radius,workers=4)
        finite=np.isfinite(distance);ids=np.minimum(ids,len(points)-1)
        delta=(points[ids]-query[:,None]).astype(np.float64)/radius
        weight=np.exp(-np.square(np.where(finite,distance/radius,10.)/.65))*finite
        total=weight.sum(1).clip(1e-8);mean=(delta*weight[...,None]).sum(1)/total[:,None]
        centered=delta-mean[:,None]
        covariance=np.einsum('bni,bnj,bn->bij',centered,centered,weight)/total[:,None,None]
        values,basis=np.linalg.eigh(covariance)
        # Columns0/1 are tangent axes; column2 is the PCA normal.
        basis=basis[:,:,[2,1,0]]
        local=np.einsum('bni,bij->bnj',delta,basis);u,v,z=local.transpose(2,0,1)
        design=np.stack((np.ones_like(u),u,v,u*u,u*v,v*v),axis=-1)
        robust=weight.copy();coefficient=np.zeros((len(query),6))
        ridge=np.diag([1e-8,1e-6,1e-6,1e-4,1e-4,1e-4])
        for iteration in range(3):
            matrix=np.einsum('bni,bnj,bn->bij',design,design,robust)+ridge
            right=np.einsum('bni,bn,bn->bi',design,z,robust)
            coefficient=np.linalg.solve(matrix,right[...,None])[...,0]
            error=(np.einsum('bni,bi->bn',design,coefficient)-z)*radius
            scale=np.maximum(.004,np.sqrt((weight*error**2).sum(1)/total))
            robust=weight*np.minimum(1.,(1.5*scale[:,None])/np.maximum(abs(error),1e-8))
        rms=np.sqrt((weight*error**2).sum(1)/total)
        ordered=np.sort(np.where(finite,scan_ids[ids],-1),axis=1)
        scans=((ordered[:,1:]!=ordered[:,:-1])&(ordered[:,1:]>=0)).sum(1)+(ordered[:,0]>=0)
        n=finite.sum(1)
        # A curved2D sheet is allowed; an approximately1D scan line or a3D
        # cloud is not. The metric residual limit is independent of curvature.
        sheet=(values[:,1]>2.5e-4)&(values[:,1]>.03*values[:,2])&(values[:,0]<.35*values[:,1])
        good=(n>=12)&(scans>=min_scans)&sheet&(rms<.025)
        quality=np.exp(-np.square(rms/.015))*np.minimum(1.,n/32)*np.minimum(1.,scans/6)*good
        bases[begin:end]=basis;coefficients[begin:end]=coefficient;confidence[begin:end]=quality
        residuals[begin:end]=rms;diversity[begin:end]=scans;support[begin:end]=n
    # Evaluate several overlapping patches at the query location. A return
    # must lie near each selected sheet; normals that disagree are not blended.
    patch_tree=cKDTree(anchors);normals=np.zeros_like(points);weights=np.zeros(len(points),np.float32)
    surface_points=points.copy()
    for begin in range(0,len(points),32768):
        end=min(len(points),begin+32768);distance,ids=patch_tree.query(points[begin:end],k=min(3,count),workers=4)
        if ids.ndim==1:ids=ids[:,None];distance=distance[:,None]
        delta=(points[begin:end,None]-anchors[ids])/radius
        local=np.einsum('bki,bkij->bkj',delta,bases[ids]);u,v,z=local.transpose(2,0,1);c=coefficients[ids]
        predicted=c[...,0]+c[...,1]*u+c[...,2]*v+c[...,3]*u*u+c[...,4]*u*v+c[...,5]*v*v
        du=c[...,1]+2*c[...,3]*u+c[...,4]*v;dv=c[...,2]+c[...,4]*u+2*c[...,5]*v
        normal=np.einsum('bkij,bkj->bki',bases[ids],np.stack((-du,-dv,np.ones_like(du)),axis=-1))
        normal/=np.linalg.norm(normal,axis=-1,keepdims=True).clip(1e-8)
        weight=confidence[ids]*np.exp(-np.square(distance/max(spacing,.01)))
        weight*=((abs(predicted-z)*radius)<.025)&(distance<radius*.6)
        best=weight.argmax(1);reference=normal[np.arange(len(best)),best]
        dot=(normal*reference[:,None]).sum(-1)
        weight*=abs(dot)>np.cos(np.deg2rad(20))
        normal*=np.where(dot<0,-1.,1.)[...,None]
        blended=(normal*weight[...,None]).sum(1);length=np.linalg.norm(blended,axis=-1)
        normals[begin:end]=blended/length[:,None].clip(1e-8)
        projected=points[begin:end,None]+((predicted-z)*radius)[...,None]*bases[ids,: ,2]
        average=(projected*weight[...,None]).sum(1)/weight.sum(1)[:,None].clip(1e-12)
        surface_points[begin:end]=np.where((length>1e-8)[:,None],average,points[begin:end])
        # Confidence is a quality, not a function of anchor-grid distance.
        selected=weight>0
        weights[begin:end]=np.where(length>1e-8,np.max(confidence[ids]*selected,axis=1),0.)
    valid=weights>.05
    normals[~valid]=0;weights[~valid]=0
    report=dict(version=VERSION,source='Aggregated training scans only; robust local quadratic MLS; overlapping patch tangent evaluation',
        returns=len(points),anchors=count,valid_anchors=int((confidence>.05).sum()),reliable_measurements=int(valid.sum()),
        radius_m=radius,anchor_spacing_m=spacing,neighbors=neighbors,min_independent_scans=min_scans,
        median_residual_m=float(np.median(residuals[confidence>.05])) if (confidence>.05).any() else None,
        median_confidence=float(np.median(weights[valid])) if valid.any() else None)
    if return_patches:
        patches=dict(anchors=anchors,bases=bases.astype(np.float32),coefficients=coefficients.astype(np.float32),
            confidence=confidence.astype(np.float32),radius=np.asarray(radius,np.float32))
        return normals,weights,report,surface_points,patches
    return (normals,weights,report,surface_points) if return_points else (normals,weights,report)
