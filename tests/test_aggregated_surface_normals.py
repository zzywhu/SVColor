import numpy as np
from src.aggregated_surface_normals import aggregated_surface_normals


def test_multiscan_quadratic_tangents_preserve_a_noisy_curved_surface():
    rng=np.random.default_rng(83);xy=rng.uniform(-.5,.5,(3000,2))
    z=1+.4*xy[:,0]**2+.2*xy[:,1]**2+rng.normal(0,.001,len(xy))
    points=np.column_stack((xy,z)).astype(np.float32);scans=np.arange(len(points))%5
    normal,weight,report=aggregated_surface_normals(points,scans,spacing=.05)
    target=np.column_stack((-.8*xy[:,0],-.4*xy[:,1],np.ones(len(xy))))
    target/=np.linalg.norm(target,axis=1,keepdims=True)
    valid=weight>.05;angle=np.rad2deg(np.arccos(abs((normal[valid]*target[valid]).sum(1)).clip(0,1)))
    assert valid.mean()>.9 and np.median(angle)<1.5 and np.quantile(angle,.9)<3
    assert report['min_independent_scans']==3


def test_multiscan_labels_reject_a_single_scan_and_rank_one_geometry():
    rng=np.random.default_rng(17);points=rng.uniform(-.4,.4,(700,3));points[:,2]=1.
    _,weight,_=aggregated_surface_normals(points,np.zeros(len(points),int),spacing=.07)
    assert not (weight>.05).any()
    line=np.column_stack((np.linspace(-.5,.5,400),np.zeros(400),np.ones(400)))
    _,weight,_=aggregated_surface_normals(line,np.arange(len(line))%4,spacing=.05)
    assert not (weight>.05).any()


def test_projected_surface_targets_denoise_without_flattening_curvature():
    rng=np.random.default_rng(93);xy=rng.uniform(-.5,.5,(2500,2))
    truth=1+.3*xy[:,0]**2+.2*xy[:,1]**2
    points=np.column_stack((xy,truth+rng.normal(0,.004,len(xy)))).astype(np.float32)
    n,w,report,p=aggregated_surface_normals(points,np.arange(len(points))%5,spacing=.05,return_points=True)
    good=w>.05;projected_truth=1+.3*p[:,0]**2+.2*p[:,1]**2
    assert np.mean((p[good,2]-projected_truth[good])**2)<.4*np.mean((points[good,2]-truth[good])**2)
