import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from src.rig_initialization import camera_poses_from_lidar, fit_shared_camera_to_body, interpolate_body_poses
from src.dataloader.pose_inputs import pose_and_coloring_indices


def test_exposure_interpolates_rotation_and_translation_with_nontrivial_mount():
    body=np.tile(np.eye(4),(2,1,1))
    body[1,:3,:3]=Rotation.from_euler('z',90,degrees=True).as_matrix()
    body[1,:3,3]=[4,2,0]
    mount=np.eye(4);mount[:3,:3]=Rotation.from_euler('x',25,degrees=True).as_matrix();mount[:3,3]=[.2,-.1,.4]
    at=interpolate_body_poses([1e9,1e9+2],body,[1e9+1])[0]
    np.testing.assert_allclose(at[:3,:3],Rotation.from_euler('z',45,degrees=True).as_matrix(),atol=1e-12)
    np.testing.assert_allclose(at[:3,3],[2,1,0])
    camera=camera_poses_from_lidar([1e9,1e9+2],body,[1e9+1],np.linalg.inv(mount))
    np.testing.assert_allclose(camera[0],np.linalg.inv(at@mount),atol=1e-12)


def test_fit_recovers_rig_and_ignores_arbitrarily_bad_heldout_poses():
    times=np.arange(5.)
    body=np.tile(np.eye(4),(5,1,1));body[:,:3,:3]=Rotation.from_euler('z',[0,10,30,50,70],degrees=True).as_matrix();body[:,0,3]=times
    mount=np.eye(4);mount[:3,:3]=Rotation.from_euler('xyz',[15,25,-30],degrees=True).as_matrix();mount[:3,3]=[.2,.3,-.1]
    camera=np.linalg.inv(body@mount)
    fit,stats=fit_shared_camera_to_body(times,body,times,camera,[1,2,4])
    np.testing.assert_allclose(fit,mount,atol=1e-12)
    camera[[0,3]]=np.nan
    changed,_=fit_shared_camera_to_body(times,body,times,camera,[1,2,4])
    np.testing.assert_allclose(changed,fit,atol=1e-12)
    assert not stats['image_pixels_used']


def test_perturbed_camera_projection_fits_input_not_nominal_calibration():
    body=np.tile(np.eye(4),(4,1,1));body[:,0,3]=[0,1,2,3]
    noisy_mount=np.eye(4);noisy_mount[:3,:3]=Rotation.from_euler('y',3,degrees=True).as_matrix();noisy_mount[:3,3]=[.1,.02,-.04]
    camera=np.linalg.inv(body@noisy_mount)
    fit,_=fit_shared_camera_to_body(np.arange(4.),body,np.arange(4.),camera,[1,2,3])
    np.testing.assert_allclose(fit,noisy_mount,atol=1e-12)
    assert not np.allclose(fit,np.eye(4))


def test_endpoint_hold_is_bounded_and_explicit_in_fit():
    body=np.tile(np.eye(4),(2,1,1));body[1,0,3]=2
    query=np.array([-.3,.5,1.5,2.5])
    cameras=camera_poses_from_lidar([0,2],body,query,np.eye(4))
    np.testing.assert_allclose(cameras[:,0,3],[0,-.5,-1.5,-2])
    _,stats=fit_shared_camera_to_body([0,2],body,query,cameras,[1,2,3])
    assert stats['endpoint_held_training_indices']==[3]
    with pytest.raises(ValueError,match='outside'):interpolate_body_poses([0,2],body,[4])


def test_all_camera_poses_include_coloring_evaluation_frames():
    poses,color,evaluation=pose_and_coloring_indices(25,8)
    np.testing.assert_array_equal(poses,np.arange(25))
    np.testing.assert_array_equal(evaluation,[0,8,16,24])
    assert not np.intersect1d(color,evaluation).size
    np.testing.assert_array_equal(np.sort(np.r_[color,evaluation]),poses)


@pytest.mark.parametrize("mount", [None])
def test_formal_snapshot_keeps_native_evaluation_pose_and_separate_color_sources(tmp_path, mount):
    # Exercise the real exporter without importing GPU-only optimizer modules.
    import ast
    from pathlib import Path
    from types import SimpleNamespace
    from src.dataloader.pose_inputs import write_camera_table
    source=ast.parse(Path('src/corner_pipeline.py').read_text())
    snapshot=next(n for n in source.body if isinstance(n,ast.FunctionDef) and n.name=='snapshot')
    namespace=dict(np=np,trajectory_file=lambda *args:None,write_camera_table=write_camera_table)
    exec(compile(ast.Module(body=[snapshot],type_ignores=[]),'snapshot','exec'),namespace)
    camera=np.tile(np.eye(4),(12,1,1));camera[:,0,3]=np.arange(12.)**2
    state=SimpleNamespace(camera=camera,mount=mount,lidar=np.eye(4)[None])
    frames=[dict(timestamp=float(i),image='unused') for i in range(12)]
    namespace['snapshot'](tmp_path,state,dict(frames=frames),np.tile(np.eye(4),(12,1,1)),np.arange(12),np.array([0,8]),np.arange(12.),[0.])
    with np.load(tmp_path/'rig.npz') as saved:
        assert ('mount' in saved) == ('bodies' in saved) == (mount is not None)
        assert (tmp_path/'camera_to_lidar.txt').exists() == (mount is not None)
        np.testing.assert_array_equal(saved['poses'],camera)
        np.testing.assert_array_equal(saved['train_ids'],np.arange(12))
        assert not np.intersect1d(saved['color_train_ids'],saved['evaluation_ids']).size
