from types import SimpleNamespace

import numpy as np
import torch

from src.camera_confidence import CameraConfidence,independent_validation,patch_information


def evidence(n=24):
    info=dict(translation_min=np.ones(n),translation_max=np.full(n,3.),translation_condition=np.full(n,1/3),
        fit_groups=np.full(n,24),neighbors=np.full(n,4),image_cells=np.full(n,8))
    check=dict(before=np.full(n,.2),after=np.full(n,.1),groups=np.full(n,10))
    poses=np.repeat(np.eye(4)[None],n,axis=0)
    return info,check,poses


def test_low_information_is_downweighted_without_mistaking_prior_for_observations():
    info,check,poses=evidence()
    info['translation_min'][3]=0
    controller=CameraConfidence(len(poses))
    controller.update(info,check,poses,poses,poses)
    assert controller.weights[3]<controller.weights[0]
    assert not controller.paused[3]
    assert controller.score[0]==1


def test_bad_camera_is_paused_then_recovered_without_leaving_ba():
    info,check,poses=evidence();controller=CameraConfidence(len(poses))
    check['after'][3]=2.
    moved=poses.copy();moved[3,0,3]=.08
    for _ in range(2):controller.update(info,check,poses,moved,poses)
    assert controller.paused[3] and controller.weights[3]==0
    assert 3 not in [controller.select(3) for _ in range(500)]
    check['before'][3]=.3;check['after'][3]=.1
    for _ in range(2):controller.update(info,check,moved,moved,poses)
    assert not controller.paused[3] and controller.weights[3]>0
    # The controller never mutates the camera table or removes any camera.
    assert controller.count==len(poses) and moved[3,0,3]==.08


def test_large_supported_correction_alone_does_not_pause_a_camera():
    info,check,poses=evidence();moved=poses.copy();moved[3,0,3]=1.
    controller=CameraConfidence(len(poses))
    for _ in range(3):controller.update(info,check,poses,moved,poses)
    assert not controller.paused[3] and controller.weights[3]>.9


def test_joint_improvement_protects_shared_extrinsic_motion_from_isolated_check():
    info,check,poses=evidence();moved=poses.copy();moved[:,0,3]=.08
    check['after'][:]=2.;check['joint_after']=np.full(len(poses),.1)
    controller=CameraConfidence(len(poses))
    for _ in range(3):controller.update(info,check,poses,moved,poses)
    assert not controller.paused.any() and (controller.weights>.9).all()


def test_sampling_neighbors_and_rng_restore_preserve_exclusion_and_weights():
    info,check,poses=evidence();controller=CameraConfidence(len(poses))
    check['after'][3]=2.;moved=poses.copy();moved[3,0,3]=.08
    for _ in range(2):controller.update(info,check,poses,moved,poses)
    controller.weights[4]=.1
    assert controller.neighbor([3,4]) is None
    assert controller.neighbor([3,4,5])==5
    restored=CameraConfidence(len(poses),state=controller.state_dict())
    assert [controller.select(0) for _ in range(100)]==[restored.select(0) for _ in range(100)]
    assert CameraConfidence(3).select(2)==2


def test_rotation_translation_coupling_is_removed_from_information():
    rng=np.random.default_rng(7);patches=30;count=patches*5
    a=np.zeros(count,dtype=int);b=np.ones(count,dtype=int)
    xyz=rng.uniform(-.5,.5,(count,3));xyz[:,2]+=4
    jac=rng.normal(size=(count,12))
    term=SimpleNamespace(a=torch.tensor(a),b=torch.tensor(b),groups=np.arange(patches),
        xyz=torch.tensor(xyz),images=torch.zeros(2,80,96))
    term.evaluate=lambda p,j:(np.ones(count),jac,np.zeros((count,12)))
    poses=np.repeat(np.eye(4)[None],2,axis=0);k=np.array([[75.,0,48],[0,75,40],[0,0,1.]])
    full=patch_information(term,poses,k)
    assert (full['translation_min']>0).all()
    jac[:,3:6]=jac[:,:3];jac[:,9:12]=jac[:,6:9]
    degenerate=patch_information(term,poses,k)
    assert (degenerate['translation_min']<1e-12).all()


def test_validation_tests_each_camera_against_unchanged_other_endpoint():
    y,x=np.mgrid[:64,:64]
    images=torch.tensor(np.stack((x/100,x/100)),dtype=torch.float64)
    xyz=np.array([[v/10,0,4.] for v in range(-2,3)])
    term=SimpleNamespace(images=images,xyz=torch.tensor(xyz),a=torch.zeros(5,dtype=torch.long),
        b=torch.ones(5,dtype=torch.long),groups=np.array([0]))
    before=np.repeat(np.eye(4)[None],2,axis=0);after=before.copy();after[:,0,3]=.1
    k=np.array([[50.,0,32],[0,50.,32],[0,0,1.]])
    result=independent_validation(term,before,after,k)
    assert (result['before']==0).all()
    assert (result['after']>0).all()
    np.testing.assert_allclose(result['joint_after'],0,atol=1e-12)
    np.testing.assert_array_equal(result['groups'],[1,1])
