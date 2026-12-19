"""Conservative, training-only multi-scan evidence for LiDAR outliers.

Repeated hits support a return; absence of a neighbor never proves free space.
Negative evidence requires another scan's measured beam to pass very close to
the queried point and terminate farther away. Occluded queries cast no vote.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree


def confidence_mean(value,weights=None):
    return value.mean() if weights is None else (value*weights).sum()/weights.sum().clamp_min(1e-8)


def distinct_scans(ids,valid):
    ordered=np.sort(np.where(valid,ids,-1),axis=1)
    return ((ordered[:,1:]!=ordered[:,:-1])&(ordered[:,1:]>=0)).sum(1)+(ordered[:,0]>=0)


class ScanBeamEvidence:
    def __init__(self,origins,directions,ranges,scan_ids,neighbors=12,beam_radius=.02,free_margin=.08):
        self.scan_ids=np.asarray(scan_ids);self.neighbors=neighbors;self.beam_radius=beam_radius;self.free_margin=free_margin
        self.ids=np.unique(scan_ids);self.origins=[];self.trees=[];self.ranges=[]
        for scan in self.ids:
            selected=np.flatnonzero(self.scan_ids==scan)
            if not np.allclose(origins[selected],origins[selected[0]],atol=1e-5):raise ValueError('Expected a scan-level sensor origin')
            self.origins.append(origins[selected[0]])
            self.trees.append(cKDTree(np.asarray(directions)[selected].astype(np.float64)))
            self.ranges.append(np.asarray(ranges)[selected])
        self.origins=np.asarray(self.origins);self.origin_tree=cKDTree(self.origins)

    def free_votes(self,points,source_scans=None,source_origins=None,chunk=32768):
        points=np.asarray(points);votes=np.zeros(len(points),np.int16)
        k=min(len(self.ids),self.neighbors+(source_scans is not None))
        for start in range(0,len(points),chunk):
            q=points[start:start+chunk]
            center=np.asarray(source_origins)[start:start+len(q)] if source_origins is not None else q
            _,near=self.origin_tree.query(center,k=k,workers=4)
            if near.ndim==1:near=near[:,None]
            current=np.zeros(len(q),np.int16)
            for scan in np.unique(near):
                rows=np.flatnonzero((near==scan).any(1))
                if source_scans is not None:rows=rows[np.asarray(source_scans)[start+rows]!=self.ids[scan]]
                if not len(rows):continue
                vector=q[rows]-self.origins[scan];distance=np.linalg.norm(vector,axis=1)
                direction=vector/distance[:,None].clip(1e-8)
                chord,beam=self.trees[scan].query(direction,k=min(3,len(self.ranges[scan])),workers=4)
                if beam.ndim==1:beam=beam[:,None];chord=chord[:,None]
                cosine=(1-.5*chord**2).clip(-1,1)
                perpendicular=distance[:,None]*np.sqrt((1-cosine**2).clip(0))
                measured=self.ranges[scan][beam];query_range=distance[:,None]*cosine
                close=perpendicular<self.beam_radius
                free=close&(measured>query_range+self.free_margin)
                # One near-exact crossing or two nearby agreeing beams; a
                # nearby hit/occluder in the same scan vetoes that scan's vote.
                crossing=((free&(perpendicular<self.beam_radius*.5)).any(1)|(free.sum(1)>=2))
                crossing&=~(close&(measured<=query_range+self.free_margin)).any(1)
                crossing&=(distance>.5)&(distance<20.)
                current[rows]+=crossing
            votes[start:start+len(q)]=current
        return votes


def echo_confidence(points,origins,directions,ranges,scan_ids,surface_points,surface_normals,surface_quality,*,neighbors=12):
    points=np.asarray(points);scan_ids=np.asarray(scan_ids);tree=cKDTree(points);count=len(points)
    repeats=np.zeros(count,np.int16)
    for start in range(0,count,32768):
        q=points[start:start+32768]
        # Match the final3cm measurement uncertainty band, rather than treating
        # a nearby surface10cm away as repeated support for the same return.
        distance,idx=tree.query(q,k=min(48,count),distance_upper_bound=.03,workers=4)
        if idx.ndim==1:idx=idx[:,None];distance=distance[:,None]
        valid=np.isfinite(distance);idx=np.minimum(idx,count-1)
        repeats[start:start+len(q)]=distinct_scans(scan_ids[idx],valid)
    evidence=ScanBeamEvidence(origins,directions,ranges,scan_ids,neighbors=neighbors)
    free=evidence.free_votes(points,source_scans=scan_ids,source_origins=origins)
    residual=abs(((points-surface_points)*surface_normals).sum(1))
    geometric=surface_quality>.05
    geometry_factor=np.ones(count,np.float32)
    geometry_factor[geometric]=.2+.8*np.exp(-.5*(residual[geometric]/.02)**2)
    weight=np.where(repeats>=3,1.,np.where(repeats==2,.85,.65)).astype(np.float32)
    weight=np.maximum(weight,np.where(geometric,np.minimum(.8,surface_quality+.35),0)).astype(np.float32)
    weight*=geometry_factor
    disputed=(free>=3)&(repeats<=2)&(free>=2*repeats)
    weight[disputed]*=.05
    report=dict(returns=count,repeat3_or_more=int((repeats>=3).sum()),single_scan=int((repeats==1).sum()),
        free3_or_more=int((free>=3).sum()),strongly_disputed=int(disputed.sum()),mean_weight=float(weight.mean()),
        weight_quantiles=np.quantile(weight,[0,.1,.5,.9,1]).tolist(),
        rule='Positive distinct scans within3cm(final return uncertainty); free votes from12nearby training scans,2cm beam radius(1cm single beam),8cm range margin. Strong conflict:free>=3,repeat<=2,free>=2*repeat. Missing evidence retains>=.65 base weight before geometric weighting.')
    return dict(weights=weight,repeats=repeats,free_votes=free,disputed=disputed),report


def cached_echo_confidence(points,origins,directions,ranges,scan_ids,surface_points,surface_normals,surface_quality,cache):
    signature=hashlib.sha256()
    for value in (points,origins,directions,ranges,scan_ids,surface_points,surface_normals,surface_quality):signature.update(np.ascontiguousarray(value).tobytes())
    signature.update(Path(__file__).read_bytes());key=signature.hexdigest();path=Path(cache)/f'{key}.npz';path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        with np.load(path) as data:return {k:data[k] for k in ('weights','repeats','free_votes','disputed')},json.loads(str(data['report']))
    data,report=echo_confidence(points,origins,directions,ranges,scan_ids,surface_points,surface_normals,surface_quality)
    report.update(cache=str(path),training_signature=key)
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as stream:np.savez_compressed(stream,**data,report=json.dumps(report))
    tmp.replace(path);return data,report


def confidence_prune_mask(points,disputed,centers,levels,support,evidence):
    """Delete only explicit conflicts; unknown support never triggers deletion."""
    from src.pure_geometry_helpers import LiDARCellSupport
    all_hits=LiDARCellSupport(points,support.minimum,support.extent,0.).keep(centers,levels)
    good_points=np.asarray(points)[~disputed]
    good_hits=LiDARCellSupport(good_points,support.minimum,support.extent,0.).keep(centers,levels)
    data=support.describe(centers,levels);sheet=data['sheet']&~data['free']
    distance=cKDTree(good_points).query(centers,workers=4)[0]
    sizes=support.extent/np.exp2(np.asarray(levels).reshape(-1).astype(float))
    far=distance>.8660254*sizes+.03
    potential=~good_hits&~sheet
    empty=np.flatnonzero(potential&~all_hits&far)
    free=np.zeros(len(centers),np.int16)
    if len(empty):free[empty]=evidence.free_votes(np.asarray(centers)[empty])
    contradicted_hit=potential&all_hits
    contradicted_empty=potential&~all_hits&far&(free>=3)
    remove=contradicted_hit|contradicted_empty
    return remove,dict(removed=int(remove.sum()),disputed_hit_cells=int(contradicted_hit.sum()),
        free_empty_cells=int(contradicted_empty.sum()),protected_hit_cells=int(good_hits.sum()),protected_sheet_cells=int(sheet.sum()),
        unknown_cells_preserved=int((~good_hits&~sheet&~remove).sum()),
        rule='Remove all-disputed-hit cells without credible sheet, or empty cells with>=3free scan votes farther than voxel circumsphere+3cm from undisputed returns; preserve all unknown cells.')


def prune_preserving_adam(model,remove):
    """Native topology pruning with exact slicing of surviving Adam moments."""
    import torch
    keep=torch.as_tensor(~np.asarray(remove),device=model.vox_key.device)
    if not keep.any():raise ValueError('Evidence pruning would erase the model')
    if keep.all():return dict(optimizer_state_preserved=True,retained_grid_points=model.num_grid_pts)
    with torch.no_grad():
        used=model.vox_key[keep].flatten().unique(sorted=True).long();old_keys=model.grid_pts_key[used].clone()
        old={g['name']:(getattr(model,g['name']),dict(model.optimizer.state.get(getattr(model,g['name']),{}))) for g in model.optimizer.param_groups}
        kept=keep.nonzero(as_tuple=True)[0]
        model.pruning(~keep)
        if not torch.equal(model.grid_pts_key,old_keys):raise AssertionError('Pruning changed grid-point order')
        for group in model.optimizer.param_groups:
            name=group['name'];original,state=old[name];new=getattr(model,name)
            index=used if name in model.grid_pts_param_lst else kept
            new.copy_(original[index])
            sliced={k:(v[index].clone() if torch.is_tensor(v) and v.shape==original.shape else v) for k,v in state.items()}
            model.optimizer.state[new]=sliced
            for key in ('exp_avg','exp_avg_sq'):
                if key in state:assert torch.equal(sliced[key],state[key][index])
    return dict(optimizer_state_preserved=True,retained_grid_points=len(used))
