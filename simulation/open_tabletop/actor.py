"""Task decisions from wrist RGB-D, measured arm q6 and static calibration only.

No simulator imports, object truth, contact feedback, measured fingers, forces,
fault case name, or external camera are inputs to this module.
"""
import numpy as np
from simulation.sensor_only.perception import camera_pose,yellow_mask
from simulation.sensor_only.active_observation import inverse_camera_pose

BLOCK_HEIGHT=.036
TCP=np.array([0.,0.,.127])
SURVEY=np.array([58.44912938126098,98.70793569629433,-73.72949637573315,-34.852940857078785,54.941131086982644,73.08183201357674])


def goal_from_rgbd(packet,cal):
    """Locate the visible green destination; no configured goal coordinate input."""
    rgb=packet.rgb.astype(float)/255
    mask=(rgb[:,:,1]>rgb[:,:,0]+.18)&(rgb[:,:,1]>rgb[:,:,2]*1.15)
    yy,xx=np.where(mask&np.isfinite(packet.depth_m))
    if len(xx)<150 or min(xx.min(),yy.min(),639-xx.max(),359-yy.max())<3:return None
    k=np.asarray(cal['K_rectified']);z=packet.depth_m[yy,xx]
    xyz=np.column_stack(((xx-k[0,2])*z/k[0,0],(yy-k[1,2])*z/k[1,1],z))
    pose=camera_pose(packet.q_deg,cal);points=xyz@pose[:3,:3].T+pose[:3,3]
    points=points[abs(points[:,2]+.0007)<.004]
    if len(points)<150:return None
    lo,hi=np.quantile(points[:,:2],[.003,.997],axis=0);span=hi-lo
    if not (.115<span[0]<.14 and .095<span[1]<.12):return None
    return dict(center_xy_m=((lo+hi)/2).tolist(),bounds_xy_m=[lo.tolist(),hi.tolist()],frame_id=packet.meta['frame_id'])


def flange(q,cal):
    return camera_pose(q,cal)@np.linalg.inv(cal['T_sdk_flange_from_rgb_optical'])


def image_features(packet):
    mask=yellow_mask(packet.rgb);yy,xx=np.where(mask)
    if len(xx)<30:return dict(visible=False,pixels=len(xx))
    return dict(visible=True,pixels=len(xx),uv=[float(np.median(xx)),float(np.median(yy))],
                bbox=[int(xx.min()),int(yy.min()),int(xx.max()),int(yy.max())])


def locate(packet,cal):
    mask=yellow_mask(packet.rgb);valid=mask&np.isfinite(packet.depth_m)&(packet.depth_m>0)
    yy,xx=np.where(valid)
    if len(xx)<80:return None
    k=np.asarray(cal['K_rectified']);z=packet.depth_m[yy,xx]
    xyz=np.column_stack(((xx-k[0,2])*z/k[0,0],(yy-k[1,2])*z/k[1,1],z))
    pose=camera_pose(packet.q_deg,cal);world=xyz@pose[:3,:3].T+pose[:3,3]
    bins=np.arange(-.02,.30,.001);counts,_=np.histogram(world[:,2],bins)
    peak=int(np.argmax(counts))
    face=world[(world[:,2]>=bins[peak])&(world[:,2]<bins[peak+1])]
    if len(face)<60:return None
    top=float(np.median(face[:,2]));xy=face[:,:2]
    # Rectangular top face of this explicitly known development block.
    best=None
    for yaw in np.arange(-90.,90.,2.):
        a=np.radians(yaw);axes=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
        lo,hi=np.quantile(xy@axes,[.01,.99],axis=0);size=hi-lo
        error=float(np.linalg.norm(size-[.048,.032]))
        if best is None or error<best[0]:best=(error,axes,(lo+hi)/2,size,yaw)
    error,axes,ctr,size,yaw=best
    if error>.012 or min(size)<.020:return None
    center=np.r_[axes@ctr,top-BLOCK_HEIGHT/2]
    return dict(center_m=center.tolist(),top_z_m=top,yaw_deg=float(yaw),long_axis_xy=axes[:,0].tolist(),
                face_size_m=size.tolist(),fit_error_m=error,frame_id=packet.meta['frame_id'])


class Actor:
    def __init__(self,cal):
        self.cal=cal;self.events=[];self.held=False;self.baseline=None;self.slip_count=0

    def log(self,kind,packet=None,**info):
        self.events.append(dict(event=kind,**({} if packet is None else dict(time_ns=packet.meta['rgb_time_ns'],
            frame_id=packet.meta['frame_id'])),**info))

    def plan(self,body,q):
        center=np.asarray(body['center_m']);length=np.r_[body['long_axis_xy'],0.];down=np.array([0.,0.,-1.])
        candidates=[]
        for pitch in (-20.,0.,20.,-35.,35.):
            a=np.radians(pitch);tilt=np.array([[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]])
            rotation=np.column_stack((length,np.cross(down,length),down))@tilt
            grasp=np.eye(4);grasp[:3,:3]=rotation;grasp[:3,3]=center+np.array([0.,0.,.003])-rotation@TCP
            goals={};seed=q
            for name,height in [('approach',.065),('grasp',0.),('lift',.075)]:
                desired=grasp.copy();desired[2,3]+=height
                result=inverse_camera_pose(desired@np.asarray(self.cal['T_sdk_flange_from_rgb_optical']),seed,self.cal,iterations=180)
                if not result['ik_passed']:break
                seed=np.array(result['q_goal_deg']);goals[name]=seed.tolist()
            if len(goals)==3:
                candidates.append(dict(goals=goals,rotation=rotation.tolist(),pitch_deg=pitch,
                                       target_from_camera=body,cost=float(np.linalg.norm(np.asarray(goals['approach'])-q))))
        if not candidates:return None
        return min(candidates,key=lambda c:c['cost'])

    def at_point(self,xy,z,rotation,q):
        desired=np.eye(4);desired[:3,:3]=rotation;desired[:3,3]=np.r_[xy,z]-np.asarray(rotation)@TCP
        result=inverse_camera_pose(desired@np.asarray(self.cal['T_sdk_flange_from_rgb_optical']),q,self.cal,iterations=180)
        if not result['ik_passed']:raise RuntimeError('CAMERA_DERIVED_PLACEMENT_IK_UNRESOLVED')
        return result['q_goal_deg']

    def observation_pose(self,shift,q,back=.06):
        desired=camera_pose(SURVEY,self.cal)
        desired[:3,3]+=np.asarray(shift)-back*desired[:3,2]
        result=inverse_camera_pose(desired,SURVEY,self.cal,iterations=200)
        if not result['ik_passed']:
            result=inverse_camera_pose(desired,q,self.cal,iterations=200)
        if not result['ik_passed']:raise RuntimeError('OBSERVATION_IK_UNRESOLVED')
        return result['q_goal_deg']

    def monitor(self,packet):
        if not self.held or self.baseline is None:return False
        feature=image_features(packet)
        shift=float(np.linalg.norm(np.asarray(feature['uv'])-self.baseline['uv'])) if feature['visible'] else None
        candidate=not feature['visible'] or shift>28.
        self.slip_count=self.slip_count+1 if candidate else 0
        if self.slip_count>=3:
            self.log('VISUAL_HOLD_LOSS_CANDIDATE',packet,pixel_shift=shift,consecutive_frames=self.slip_count)
            self.held=False
            return True
        return False


def task(bridge,actor):
    """The bridge exposes only packets and command execution; no scene state."""
    # This fixed survey shift selects a workcell view, not the target coordinate
    # used for transport: that coordinate must be observed in the green pixels.
    bridge.move(SURVEY,'initial_workspace_survey',None)
    goal_view=bridge.compute(lambda:actor.observation_pose([-.02,-.145,0.],SURVEY))
    bridge.move(goal_view,'destination_search',None)
    destinations=[]
    for _ in range(4):
        packet=bridge.observe('destination_localize');g=bridge.compute(lambda:goal_from_rgbd(packet,actor.cal))
        if g:destinations.append(g)
        bridge.wait(.15,'destination_localize',None)
    if len(destinations)<3:return 'DESTINATION_NOT_VISUALLY_LOCALIZED'
    goal=np.asarray(destinations[-1]['center_xy_m']);goal_bounds=np.array(destinations[-1]['bounds_xy_m'])
    actor.log('DESTINATION_FOUND_FROM_WRIST_RGBD',packet,goal=destinations[-1])
    initial_anchor=None;last_body=None
    for attempt in range(3):
        actor.held=False;actor.slip_count=0
        bridge.move(SURVEY,'survey',None)
        observations=[]
        for _ in range(5):
            packet=bridge.observe('discover');body=bridge.compute(lambda:locate(packet,actor.cal))
            if body is not None:observations.append(body)
            bridge.wait(.15,'discover',None)
        if len(observations)<3:return 'TARGET_NOT_LOCALIZED'
        if np.ptp(np.asarray([x['center_m'] for x in observations[-3:]]),axis=0).max()>.003:return 'TARGET_NOT_STABLE'
        body=observations[-1];last_body=body
        if initial_anchor is None:initial_anchor=np.asarray(body['center_m'])
        actor.log('TARGET_FOUND_FROM_WRIST_RGBD',packet,attempt=attempt,body=body)
        if attempt:
            actor.log('RELOCALIZED_FOR_RETRY',packet,attempt=attempt,new_center_m=body['center_m'])
        bridge.grip(.035,1.,'open_after_visual_localization',None)
        plan=bridge.compute(lambda:actor.plan(body,packet.q_deg))
        if plan is None:return 'NO_CAMERA_DERIVED_GRASP_IK'
        current_packet=bridge.observe('plan_recheck')
        current_body=bridge.compute(lambda:locate(current_packet,actor.cal))
        if current_body is None or np.linalg.norm(np.array(current_body['center_m'])-body['center_m'])>.003:
            return 'CAMERA_TARGET_CHANGED_DURING_PLANNING'
        actor.log('CAMERA_DERIVED_GRASP_PLAN',packet,attempt=attempt,plan=plan)
        bridge.move(plan['goals']['approach'],'approach',None)
        bridge.move(plan['goals']['grasp'],'descend',None)
        bridge.grip(0.,2.,'close',None)
        baseline_packet=bridge.observe('prelift');baseline=bridge.compute(lambda:image_features(baseline_packet))
        actor.log('PRELIFT_RGB_BASELINE',baseline_packet,features=baseline)
        bridge.move(plan['goals']['lift'],'test_lift',None)
        after=[]
        for _ in range(5):
            packet=bridge.observe('verify_lift');feature=bridge.compute(lambda:image_features(packet));surface=bridge.compute(lambda:locate(packet,actor.cal))
            shift=float(np.linalg.norm(np.asarray(feature['uv'])-baseline['uv'])) if feature['visible'] and baseline['visible'] else None
            after.append(dict(feature=feature,shift=shift,surface=surface))
            bridge.wait(.12,'verify_lift',None)
        seen_table=sum(x['surface'] is not None and abs(x['surface']['top_z_m']-.035)<.008 for x in after)
        stable_rgb=sum(x['shift'] is not None and x['shift']<22 for x in after)
        actor.log('LIFT_VISUAL_CHECK',packet,attempt=attempt,table_observations=seen_table,stable_rgb=stable_rgb,samples=after)
        if seen_table>=3:
            actor.log('EMPTY_GRASP_CONFIRMED_BY_TABLE_RGBD_AFTER_LIFT',packet,attempt=attempt)
            bridge.next_attempt();continue
        if stable_rgb<3:
            actor.log('UNRESOLVED_LIFT_REOBSERVE_INSTEAD_OF_GUESS',packet,attempt=attempt)
            bridge.move(SURVEY,'empty_reobserve',None)
            on_table=[]
            for _ in range(5):
                packet=bridge.observe('empty_confirm');visible=bridge.compute(lambda:locate(packet,actor.cal))
                if visible and abs(visible['top_z_m']-.035)<.008:on_table.append(visible)
                bridge.wait(.15,'empty_confirm',None)
            if len(on_table)>=3:
                actor.log('EMPTY_GRASP_CONFIRMED_BY_TABLE_RGBD_AFTER_LIFT',packet,attempt=attempt,body=on_table[-1])
                bridge.next_attempt();continue
            return 'LIFT_HOLDING_VISUALLY_UNRESOLVED'
        actor.held=True;actor.baseline=after[-1]['feature'];actor.log('HOLDING_FROM_RGB_AND_Q_LIFT',packet,attempt=attempt)
        bridge.wait(1.,'held_check',actor.monitor)
        rotation=np.array(plan['rotation']);midxy=(np.array(body['center_m'][:2])+goal)/2
        mid=bridge.compute(lambda:actor.at_point(midxy,.11,rotation,packet.q_deg),actor.monitor)
        interrupted=not actor.held or bridge.move(mid,'transport',actor.monitor)
        if not interrupted:
            current_q=bridge.observe('transport_goal').q_deg
            top=bridge.compute(lambda:actor.at_point(goal,.11,rotation,current_q),actor.monitor)
            interrupted=not actor.held or bridge.move(top,'transport',actor.monitor)
        if interrupted or not actor.held:
            actor.log('STOP_AND_REOBSERVE_AFTER_HOLD_LOSS',bridge.observe('freeze'),attempt=attempt)
            # Grip stays commanded closed while surveying. Loss is confirmed only
            # after the table target has been reobserved; absence is not failure.
            bridge.move(SURVEY,'recovery_search',None)
            resting=[]
            for _ in range(6):
                packet=bridge.observe('recovery_localize');current=bridge.compute(lambda:locate(packet,actor.cal))
                if current and abs(current['top_z_m']-.035)<.008:resting.append(current)
                bridge.wait(.15,'recovery_localize',None)
            if len(resting)<3:return 'HOLD_LOSS_NOT_CONFIRMED_ON_TABLE'
            actor.log('DROPPED_OBJECT_REFOUND_ON_OPEN_TABLE',packet,attempt=attempt,body=resting[-1])
            bridge.next_attempt();continue
        current_q=bridge.observe('preplace').q_deg
        # A low hover release avoids relying on unobserved contact/force to seat
        # a tilted grasp. The object settles under gravity and must subsequently
        # pass the same RGB-D placement check. This is not precision insertion.
        down=bridge.compute(lambda:actor.at_point(goal,.040,rotation,current_q),actor.monitor)
        if not actor.held:return 'HOLD_LOSS_DURING_PLACEMENT_PLANNING'
        actor.log('LOW_HOVER_PLACEMENT_PLAN',bridge.observe('place_plan'),tool_point_height_m=.040)
        bridge.move(down,'place_lowering',actor.monitor)
        if not actor.held:return 'HOLD_LOSS_DURING_PLACEMENT'
        actor.held=False;bridge.grip(.035,1.5,'release',None)
        bridge.move(top,'retreat',None)
        bridge.move(goal_view,'final_observation',None)
        final=[]
        for _ in range(8):
            packet=bridge.observe('verify_task');current=bridge.compute(lambda:locate(packet,actor.cal))
            if current:final.append(current)
            bridge.wait(.15,'verify_task',None)
        if len(final)>=5:
            points=np.array([x['center_m'] for x in final[-5:]])
            contained=(points[:,:2]>goal_bounds[0]+[.024,.016]).all() and (points[:,:2]<goal_bounds[1]-[.024,.016]).all()
            if contained and abs(np.median(points[:,2])-.017)<.008 and np.ptp(points,axis=0).max()<.003:
                actor.log('TASK_COMPLETE_FROM_WRIST_RGBD',packet,attempts=attempt+1,centers_m=points.tolist())
                return 'SUCCESS'
        return 'FINAL_PLACEMENT_NOT_VISUALLY_VERIFIED'
    return 'RETRY_LIMIT_REACHED'
