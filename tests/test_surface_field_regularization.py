import numpy as np
import pytest
from src.surface_field_regularization import evaluate_patch_samples,tangential_density_loss,scheduled_density_lr
from src.pure_geometry_training import options


def test_quadratic_samples_follow_curvature_and_metric_normal_offsets():
    torch=pytest.importorskip('torch')
    anchors=torch.zeros(2,3);basis=torch.eye(3).repeat(2,1,1)
    coeff=torch.zeros(2,6);coeff[:,3]=.5
    uv=torch.tensor([[.2,.1],[-.2,-.1]]);offset=torch.tensor([0.,.03])
    point,normal=evaluate_patch_samples(anchors,basis,coeff,uv,offset,.2)
    expected=torch.tensor([[-.2,0.,1.],[.2,0.,1.]])
    expected/=expected.norm(dim=1,keepdim=True)
    torch.testing.assert_close(normal,expected)
    torch.testing.assert_close(point-offset[:,None]*normal,torch.tensor([[.04,.02,.004],[-.04,-.02,.004]]))


def test_tangential_loss_removes_tilt_without_rewarding_normal_amplitude():
    torch=pytest.importorskip('torch')
    bits=torch.tensor(list(np.ndindex(2,2,2)),dtype=torch.float32)
    tilt=torch.tensor(.4,requires_grad=True);normal_slope=torch.tensor(1.,requires_grad=True)
    density=bits[:,0]*tilt+bits[:,2]*normal_slope
    loss,count,inside=tangential_density_loss(density,torch.arange(8)[None],torch.zeros(1,3),torch.ones(1,1),
        torch.tensor([0]),torch.tensor([[.5,.5,.5]]),torch.tensor([[0.,0.,1.]]),torch.ones(1))
    a,b=torch.autograd.grad(loss,(tilt,normal_slope))
    assert count==inside==1 and loss>0 and a>0 and abs(b)<1e-6


def test_curved_bilinear_surface_is_not_flattened_and_missing_leaves_are_skipped():
    torch=pytest.importorskip('torch')
    bits=torch.tensor(list(np.ndindex(2,2,2)),dtype=torch.float32)
    density=(bits[:,2]-.3*bits[:,0]*bits[:,1]).requires_grad_()
    q=torch.tensor([[.3,.6,.054],[.8,.2,.048]])
    normal=torch.stack((-.3*q[:,1],-.3*q[:,0],torch.ones(2)),dim=1);normal/=normal.norm(dim=1,keepdim=True)
    loss,count,inside=tangential_density_loss(density,torch.arange(8)[None],torch.zeros(1,3),torch.ones(1,1),
        torch.tensor([0,-1]),q,normal,torch.ones(2))
    assert loss<1e-10 and count==inside==1
    loss.backward();assert torch.isfinite(density.grad).all()


def test_decay_is_monotonic_and_only_enabled_for_fixed_topology():
    values=[scheduled_density_lr(.003125,.1,x,5000,10000) for x in range(5000,10001,100)]
    assert values[0]==pytest.approx(.003125) and values[-1]==pytest.approx(.0003125)
    assert np.all(np.diff(values)<0)
    for argv in [['--density-lr-final-scale','.1'],['--surface-field-weight','nan'],['--surface-field-batch','0']]:
        with pytest.raises(SystemExit):options(argv)
    assert options(['--freeze-topology','--density-lr-final-scale','.1']).density_lr_final_scale==.1
