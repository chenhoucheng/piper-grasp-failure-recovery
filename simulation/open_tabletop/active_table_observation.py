"""Keep grip closed and seek stable tabletop evidence using RGB-D and q only."""
import numpy as np
from simulation.sensor_only.perception import camera_pose
from simulation.open_tabletop.actor import SURVEY
from simulation.open_tabletop.recovery_perception import locate_box,TABLE_Z


def stable_target(pairs):
    if len(pairs)<3:return None
    recent=pairs[-3:];bodies=[body for _,body in recent]
    if np.ptp(np.array([b['center_m'] for b in bodies]),axis=0).max()>.003:return None
    if len({b['height_m'] for b in bodies})!=1:return None
    if any(abs(np.dot(b['long_axis_xy'],bodies[-1]['long_axis_xy']))<np.cos(np.radians(6.)) for b in bodies):return None
    return recent[-1]


def confirm_table_target(bridge,actor):
    def collect(phase):
        pairs=[];packet=None;seen=set();last_sequence=-1;last_time=-1
        for _ in range(6):
            packet=bridge.observe(phase);meta=packet.meta
            if meta['frame_id'] in seen or meta['sequence']<=last_sequence or meta['rgb_time_ns']<=last_time:
                pairs=[]
                actor.log('ACTIVE_TABLE_OBSERVATION_SOURCE_REJECTED',packet)
                continue
            seen.add(meta['frame_id']);last_sequence=meta['sequence'];last_time=meta['rgb_time_ns']
            body=bridge.compute(lambda:locate_box(packet,actor.cal))
            if body is not None and abs(body['bottom_z_m']-TABLE_Z)<=.004:pairs.append((packet,body))
            else:pairs=[]
            bridge.wait(.15,phase,None)
        return stable_target(pairs),packet
    found,packet=collect('recovery_localize')
    if found:return found
    actor.log('CLOSED_VIEW_TARGET_UNRESOLVED',packet)
    # Fixed camera-relative workcell offsets, not an unseen target coordinate.
    survey_camera=camera_pose(SURVEY,actor.cal)
    shifts=[.03*survey_camera[:3,0],-.03*survey_camera[:3,0],.03*survey_camera[:3,1]]
    for view,shift in enumerate(shifts,1):
        actor.log('ACTIVE_CLOSED_GRIP_OBSERVATION_STARTED',packet,view_index=view,camera_shift_m=shift.tolist())
        try:goal=bridge.compute(lambda:actor.observation_pose(shift,packet.q_deg,back=0.))
        except RuntimeError as e:
            if str(e)!='OBSERVATION_IK_UNRESOLVED':raise
            actor.log('ACTIVE_OBSERVATION_IK_REJECTED',packet,view_index=view)
            continue
        bridge.move(goal,'closed_grip_active_observation',None)
        found,packet=collect('closed_grip_table_confirmation')
        if found:
            source,body=found
            actor.log('ACTIVE_TABLE_TARGET_CONFIRMED',source,view_index=view,body=body)
            return found
    actor.log('ACTIVE_TABLE_TARGET_STILL_UNKNOWN',packet)
    return None
