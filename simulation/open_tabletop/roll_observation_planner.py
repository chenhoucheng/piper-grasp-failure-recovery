"""Camera/q-only roll alternatives for a previously observed workcell view.

Same nominal camera eye and optical axis;roll is free within a bounded grid.
Projection checks are endpoint framing checks,not collision-path admission.
"""
import numpy as np
from simulation.sensor_only.perception import camera_pose
from simulation.sensor_only.active_observation import inverse_camera_pose

ROLL_GRID=(0.,-30.,30.,-60.,60.,-90.,90.)

def framing(pose,bounds,cal):
    lo,hi=np.asarray(bounds);lo=lo-.04;hi=hi+.04
    points=np.array([[x,y,z] for x in [lo[0],hi[0]] for y in [lo[1],hi[1]] for z in [-.001,.05]])
    local=(points-pose[:3,3])@pose[:3,:3];z=local[:,2]
    if np.any(z<=0):return dict(passed=False,min_pixel_margin=-1e9)
    pixels=local@np.asarray(cal['K_rectified']).T;uv=pixels[:,:2]/pixels[:,2,None]
    margin=float(min(uv[:,0].min(),uv[:,1].min(),cal['width']-1-uv[:,0].max(),cal['height']-1-uv[:,1].max()))
    depth_ok=bool(z.min()>=cal['depth_working_range_m'][0] and z.max()<=cal['depth_working_range_m'][1])
    return dict(passed=depth_ok and margin>=12.,min_pixel_margin=margin,min_depth_m=float(z.min()),max_depth_m=float(z.max()),
        configured_goal_neighborhood_margin_m=.04,configured_height_range_m=[-.001,.05])

def propose(cal,legacy_q,current_q,goal_bounds):
    current=np.asarray(current_q,dtype=float);legacy=np.asarray(legacy_q,dtype=float);base=camera_pose(legacy,cal);pool=[];rejected=[]
    for roll in ROLL_GRID:
        a=np.radians(roll);r=np.array([[np.cos(a),-np.sin(a),0],[np.sin(a),np.cos(a),0],[0,0,1]])
        desired=base.copy();desired[:3,:3]=base[:3,:3]@r
        if roll==0.:answer=dict(q_goal_deg=legacy.tolist(),ik_passed=True,position_error_m=0.,rotation_error_deg=0.)
        else:answer=inverse_camera_pose(desired,current,cal,iterations=200)
        if not answer['ik_passed']:rejected.append(dict(roll_deg=roll,reason='IK'));continue
        q=np.asarray(answer['q_goal_deg']);pose=camera_pose(q,cal);coverage=framing(pose,goal_bounds,cal)
        delta=abs(q-current)
        entry=dict(roll_deg=roll,q_goal_deg=q.tolist(),delta_q6_deg=(q-current).tolist(),
            max_wrist_axis_delta_deg=float(delta[3:].max()),wrist6_delta_deg=float(delta[5]),
            cost=float(3*delta[5]+delta[3:5].sum()+.1*delta[:3].sum()+.05*abs(roll)),coverage=coverage,
            position_error_m=answer['position_error_m'],rotation_error_deg=answer['rotation_error_deg'])
        if coverage['passed']:pool.append(entry)
        else:rejected.append(dict(roll_deg=roll,reason='PROJECTED_WORKCELL_COVERAGE',coverage=coverage))
    if pool:chosen=min(pool,key=lambda x:x['cost']);fallback=False
    else:
        delta=abs(legacy-current);chosen=dict(roll_deg=0.,q_goal_deg=legacy.tolist(),delta_q6_deg=(legacy-current).tolist(),max_wrist_axis_delta_deg=float(delta[3:].max()),wrist6_delta_deg=float(delta[5]),coverage=framing(base,goal_bounds,cal));fallback=True
    return dict(chosen=chosen,candidates=pool,rejected=rejected,legacy_q_goal_deg=legacy.tolist(),current_q_deg=current.tolist(),legacy_wrist6_delta_deg=float(abs(legacy[5]-current[5])),
        legacy_fallback=fallback,scope='endpoint IK/framing proposal only;full dynamics/perception regression required',online_inputs='measured q6,static calibration,previously RGB-D-observed goal bounds and own stored observation command')
