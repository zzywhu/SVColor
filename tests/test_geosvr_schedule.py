import numpy as np

from src.geosvr_schedule import CoupledSchedule,projected_motion,desired_sh_degree


def test_delayed_sh_keeps_native_default_and_restores_final_capacity():
    assert desired_sh_degree(1000,0,1000,3) is None
    assert [desired_sh_degree(i,5000,1000,3) for i in (1000,4999,5000,5999,6000,7000,20000)]==[0,0,1,1,2,3,3]


def test_structure_waits_for_pose_and_complete_map_coverage():
    schedule=CoupledSchedule(20000,361)
    assert schedule.pose_due(1000)
    assert schedule.adaptation(1000,True,True)==(False,False)
    schedule.after_pose(1000,dict(supported_cameras=361,median_px=2.,p90_px=4.),True)
    assert schedule.adaptation(1360,False,False)==(False,False)
    assert schedule.adaptation(1361,False,False)==(False,False)
    for camera in range(361):schedule.observe_camera(camera)
    assert schedule.adaptation(1361,False,False)==(True,True)
    assert schedule.adaptation(1362,False,False)==(False,False)
    assert schedule.pose_due(1500)


def test_recovery_ablations_preserve_the_other_schedule_rules():
    schedules={name:CoupledSchedule(20000,361,recovery=name) for name in ('coverage','steps','none')}
    for schedule in schedules.values():
        schedule.after_pose(1000,dict(supported_cameras=361,median_px=2.,p90_px=4.,accepted_steps=3),True)
        assert schedule.next_pose==1500 and schedule.pose_until==17000
    assert schedules['none'].recovered(1001)
    assert not schedules['steps'].recovered(1360)
    assert schedules['steps'].recovered(1361)
    assert not schedules['coverage'].recovered(1361)
    for camera in range(361):schedules['coverage'].observe_camera(camera)
    assert schedules['coverage'].recovered(1361)


def test_no_false_convergence_with_missing_support_and_budget_polish():
    schedule=CoupledSchedule(20000,361)
    for i in (1000,1500,2000):
        schedule.after_pose(i,dict(supported_cameras=30,median_px=0.,p90_px=0.),False)
    assert schedule.stable_rounds==0
    for i in (2500,3000,3500):
        schedule.after_pose(i,dict(supported_cameras=361,median_px=.1,p90_px=.3,accepted_steps=1),True)
    assert schedule.stable_rounds==3 and schedule.next_pose==5000
    assert not schedule.pose_due(17001)
    for camera in range(361):schedule.observe_camera(camera)
    assert schedule.adaptation(18000,True,True)==(True,True)
    assert schedule.adaptation(19000,True,True)==(False,False)


def test_decay_waits_for_recent_camera_motion():
    schedule=CoupledSchedule(20000,361)
    schedule.after_pose(17000,dict(supported_cameras=361,median_px=1.,p90_px=2.),True)
    for camera in range(361):schedule.observe_camera(camera)
    assert not schedule.decay_due(18999)
    assert schedule.decay_due(19000)
    schedule.lr_decayed=True
    assert not schedule.decay_due(19500)


def test_pose_motion_is_measured_in_pixels():
    before=np.eye(4)[None]
    after=before.copy();after[0,0,3]=.01
    k=np.array([[500.,0.,375.],[0.,500.,375.],[0.,0.,1.]])
    result=projected_motion(before,after,np.array([[0.,0.,2.],[0.,0.,10.]]),[0,0],k)
    assert result['supported_cameras']==1
    np.testing.assert_allclose(result['median_px'],1.5)
    np.testing.assert_allclose(result['p90_px'],2.3)


def test_overdue_pose_cannot_starve_pending_subdivision():
    schedule=CoupledSchedule(20000,361)
    schedule.after_pose(1500,dict(supported_cameras=361,median_px=1.,p90_px=2.),True)
    assert schedule.adaptation(2000,True,True)==(False,False)
    for camera in range(361):schedule.observe_camera(camera)
    assert schedule.pose_due(2100)
    assert schedule.adaptation(2100,False,False)==(True,True)
    assert not schedule.pose_due(2100)
    assert schedule.pose_due(2200)
