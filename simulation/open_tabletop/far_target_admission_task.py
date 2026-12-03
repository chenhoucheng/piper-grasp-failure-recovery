"""Live RGB-D destination/target acquisition followed by original plan refusal.
This bounded admission route is not a completed pickup/recovery trajectory.
"""
import numpy as np
from simulation.open_tabletop.actor import SURVEY,goal_from_rgbd
from simulation.open_tabletop.recovery_perception import locate_box
def task(b,a,public_view):
    b.move(SURVEY,'initial_workspace_survey',None)
    view=b.compute(lambda:a.observation_pose([-.02,-.145,0.],SURVEY));b.move(view,'destination_search',None);goals=[]
    for _ in range(4):
        packet=b.observe('destination_localize');g=b.compute(lambda:goal_from_rgbd(packet,a.cal))
        if g:goals.append(g)
        b.wait(.15,'destination_localize',None)
    if len(goals)<3:return 'DESTINATION_NOT_VISUALLY_LOCALIZED'
    a.log('DESTINATION_FOUND_FROM_WRIST_RGBD',packet,goal=goals[-1]);b.move(public_view,'far_target_admission_view',None);b.grip(.035,1.,'open_before_discover',None);bodies=[]
    for _ in range(5):
        packet=b.observe('discover');body=b.compute(lambda:locate_box(packet,a.cal))
        if body is not None:bodies.append(body)
        b.wait(.15,'discover',None)
    if len(bodies)<3:return 'TARGET_NOT_LOCALIZED'
    if np.ptp(np.array([x['center_m'] for x in bodies[-3:]]),axis=0).max()>.003:return 'TARGET_NOT_STABLE'
    body=bodies[-1];a.log('TARGET_FOUND_FROM_WRIST_RGBD',packet,attempt=0,body=body)
    plan=b.compute(lambda:a.plan(body,packet.q_deg))
    if plan is not None:return 'FAR_TARGET_UNEXPECTED_ADMITTED_PLAN'
    a.log('NO_REACHABLE_COMPLETE_PLAN',packet,attempt=0,body=body)
    return 'NO_CAMERA_DERIVED_GRASP_IK'
