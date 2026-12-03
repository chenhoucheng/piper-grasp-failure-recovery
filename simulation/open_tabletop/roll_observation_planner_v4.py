"""Bounded goal-centered observation eyes;camera/q and static calibration only."""
import numpy as np
from simulation.sensor_only.perception import camera_pose
from simulation.sensor_only.active_observation import inverse_camera_pose,look_at
from simulation.open_tabletop.roll_observation_planner import framing

EYE_HEIGHTS=(.30,.34)
EYE_OFFSETS=(-.06,0.,.06)

def propose(cal,legacy_q,current_q,goal_bounds):
    current=np.asarray(current_q,dtype=float);legacy=np.asarray(legacy_q,dtype=float);bounds=np.asarray(goal_bounds,dtype=float)
    if current.shape!=(6,) or legacy.shape!=(6,) or not np.isfinite(current).all() or not np.isfinite(legacy).all():raise ValueError('INVALID_OBSERVATION_Q6')
    if bounds.shape!=(2,2) or not np.isfinite(bounds).all() or not(bounds[1]>bounds[0]).all():raise ValueError('INVALID_OBSERVED_GOAL_BOUNDS')
    base=camera_pose(legacy,cal);now=camera_pose(current,cal)
    target=np.r_[np.asarray(goal_bounds).mean(axis=0),.02];pool=[];rejected=[]
    for height in EYE_HEIGHTS:
        for dx in EYE_OFFSETS:
            for dy in EYE_OFFSETS:
                eye=np.r_[target[:2]+[dx,dy],height]
                for family,right in [('current',now[:3,0]),('legacy',base[:3,0])]:
                    desired=look_at(eye,target,right);answer=inverse_camera_pose(desired,current,cal,iterations=200)
                    if not answer['ik_passed']:rejected.append(dict(family=family,eye_offset_m=[dx,dy,height],reason='IK'));continue
                    q=np.asarray(answer['q_goal_deg']);coverage=framing(camera_pose(q,cal),goal_bounds,cal);delta=abs(q-current)
                    entry=dict(family=family,eye_offset_m=[dx,dy,height],roll_deg=None,q_goal_deg=q.tolist(),delta_q6_deg=(q-current).tolist(),max_wrist_axis_delta_deg=float(delta[3:].max()),wrist6_delta_deg=float(delta[5]),
                        cost=float(3*delta[5]+delta[3:5].sum()+.1*delta[:3].sum()),coverage=coverage,position_error_m=answer['position_error_m'],rotation_error_deg=answer['rotation_error_deg'])
                    if coverage['passed']:pool.append(entry)
                    else:rejected.append(dict(family=family,eye_offset_m=[dx,dy,height],reason='PROJECTED_WORKCELL_COVERAGE',coverage=coverage))
    if pool:chosen=min(pool,key=lambda x:x['cost']);fallback=False
    else:
        delta=abs(legacy-current);chosen=dict(family='fallback',roll_deg=0.,q_goal_deg=legacy.tolist(),delta_q6_deg=(legacy-current).tolist(),max_wrist_axis_delta_deg=float(delta[3:].max()),wrist6_delta_deg=float(delta[5]),coverage=framing(base,goal_bounds,cal));fallback=True
    return dict(chosen=chosen,candidates=pool,rejected=rejected,legacy_q_goal_deg=legacy.tolist(),current_q_deg=current.tolist(),legacy_wrist6_delta_deg=float(abs(legacy[5]-current[5])),legacy_fallback=fallback,
        observed_goal_bounds_xy_m=np.asarray(goal_bounds).tolist(),configured_aim_height_m=.02,
        scope='endpoint IK/framing proposal only;full dynamics/perception regression required',online_inputs='measured q6,static calibration,previously RGB-D-observed goal bounds and own stored observation command')
