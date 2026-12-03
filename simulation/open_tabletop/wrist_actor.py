"""Whole-task wrist travel scoring for camera-derived rectangular-block grasps."""
import numpy as np
from simulation.open_tabletop.symmetric_actor import SymmetricActor
from simulation.open_tabletop.actor import TCP
from simulation.sensor_only.active_observation import inverse_camera_pose


class WristActor(SymmetricActor):
    def plan(self,body,q):
        destination=next((e['goal']['center_xy_m'] for e in reversed(self.events)
                          if e['event']=='DESTINATION_FOUND_FROM_WRIST_RGBD'),None)
        if destination is None:return None
        center=np.asarray(body['center_m']);axis=np.r_[body['long_axis_xy'],0.];down=np.array([0.,0.,-1.])
        candidates=[]
        for sign in (1,-1):
            length=sign*axis
            for pitch in (0.,-20.,20.,-35.,35.):
                a=np.radians(pitch);tilt=np.array([[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]])
                rotation=np.column_stack((length,np.cross(down,length),down))@tilt
                center_goal=center+np.array([0.,0.,.003])
                mid=(center[:2]+np.asarray(destination))/2
                points=[('approach',center_goal+[0,0,.065]),('grasp',center_goal),('lift',center_goal+[0,0,.075]),
                        ('transport_mid',np.r_[mid,.11]),('transport_goal',np.r_[destination,.11]),
                        ('place_hover',np.r_[destination,.040]),('retreat',np.r_[destination,.11])]
                wrist_seed=np.asarray(q).copy();wrist_seed[5]=-90. if sign==1 else 90.
                for initial in (np.asarray(q),wrist_seed):
                    seed=initial;goals={}
                    for name,point in points:
                        desired=np.eye(4);desired[:3,:3]=rotation;desired[:3,3]=point-rotation@TCP
                        answer=inverse_camera_pose(desired@np.asarray(self.cal['T_sdk_flange_from_rgb_optical']),seed,self.cal,iterations=180)
                        if not answer['ik_passed']:break
                        seed=np.array(answer['q_goal_deg']);goals[name]=seed.tolist()
                    if len(goals)!=len(points):continue
                    path=np.vstack([q,*[goals[name] for name,_ in points]])
                    delta=np.abs(np.diff(path,axis=0))
                    total=float(delta[:,5].sum());maximum=float(delta[:,5].max())
                    # Joint 6 is limited; never wrap angles across +/-180 degrees.
                    if maximum>60.:continue
                    cost=2.*total+5.*maximum+.20*float(delta[:,:5].sum())+.4*abs(pitch)
                    candidates.append(dict(goals={name:goals[name] for name in ['approach','grasp','lift']},
                        full_task_goals_deg=goals,rotation=rotation.tolist(),pitch_deg=pitch,yaw_sign=sign,
                        target_from_camera=body,initial_ik_seed_deg=initial.tolist(),cost=cost,
                        wrist_total_deg=total,wrist_max_segment_deg=maximum,
                        wrist_approach_change_deg=float(abs(goals['approach'][5]-q[5])),
                        scoring='full grasp/lift/transport/place/retreat direct joint travel; unchanged IK limits'))
                    break
        if not candidates:return None
        chosen=min(candidates,key=lambda c:c['cost']);chosen['ik_candidates']=len(candidates)
        return chosen
