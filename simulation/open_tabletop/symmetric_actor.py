"""Known rectangular-block grasp symmetry and alternative wrist IK seeds.

The controller still receives only camera-derived geometry and measured q6.
No scenario, simulator or object truth is available here.
"""
import numpy as np
from simulation.open_tabletop.actor import Actor,TCP
from simulation.sensor_only.active_observation import inverse_camera_pose


class SymmetricActor(Actor):
    def plan(self,body,q):
        center=np.asarray(body['center_m']);axis=np.r_[body['long_axis_xy'],0.];down=np.array([0.,0.,-1.])
        candidates=[]
        for sign in (1,-1):
            length=sign*axis
            for pitch in (-20.,0.,20.,-35.,35.):
                a=np.radians(pitch);tilt=np.array([[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]])
                rotation=np.column_stack((length,np.cross(down,length),down))@tilt
                grasp=np.eye(4);grasp[:3,:3]=rotation;grasp[:3,3]=center+np.array([0.,0.,.003])-rotation@TCP
                wrist_seed=np.asarray(q).copy();wrist_seed[5]=-90. if sign==1 else 90.
                for initial in (wrist_seed,np.asarray(q)):
                    seed=initial;goals={}
                    for name,height in [('approach',.065),('grasp',0.),('lift',.075)]:
                        desired=grasp.copy();desired[2,3]+=height
                        result=inverse_camera_pose(desired@np.asarray(self.cal['T_sdk_flange_from_rgb_optical']),seed,self.cal,iterations=180)
                        if not result['ik_passed']:break
                        seed=np.array(result['q_goal_deg']);goals[name]=seed.tolist()
                    if len(goals)==3:
                        candidates.append(dict(goals=goals,rotation=rotation.tolist(),pitch_deg=pitch,yaw_sign=sign,
                            target_from_camera=body,initial_ik_seed_deg=initial.tolist(),
                            cost=float(np.linalg.norm(np.asarray(goals['approach'])-q))))
                        break
        if not candidates:return None
        answer=min(candidates,key=lambda c:c['cost']);answer['ik_candidates']=len(candidates)
        return answer
