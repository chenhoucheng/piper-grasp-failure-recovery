"""Camera/q recovery with a stable out-of-goal regrasp branch.
Derived from the frozen active task. Missing or ambiguous placement is UNKNOWN.
"""
import numpy as np
from simulation.open_tabletop.actor import SURVEY,image_features,goal_from_rgbd
from simulation.open_tabletop.active_table_observation import confirm_table_target
from simulation.open_tabletop.placement_decision import evaluate_placement
from simulation.open_tabletop.recovery_perception import locate_box as locate,footprint,TABLE_Z


def resting_on_table(body):
    return body is not None and abs(body['bottom_z_m']-TABLE_Z)<=.004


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
    discovery_pose=SURVEY
    for attempt in range(3):
        actor.held=False;actor.slip_count=0
        bridge.move(discovery_pose,'survey',None)
        bridge.grip(.035,1.,'open_before_discover',None)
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
        for planning_round in range(3):
            plan=bridge.compute(lambda:actor.plan(body,packet.q_deg))
            if plan is None:
                actor.log('NO_REACHABLE_COMPLETE_PLAN',packet,attempt=attempt,body=body)
                return 'NO_CAMERA_DERIVED_GRASP_IK'
            current_packet=bridge.observe('plan_recheck')
            current_body=bridge.compute(lambda:locate(current_packet,actor.cal))
            position_ok=current_body is not None and np.linalg.norm(np.array(current_body['center_m'])-body['center_m'])<=.003
            axis_ok=current_body is not None and abs(float(np.dot(current_body['long_axis_xy'],body['long_axis_xy'])))>=np.cos(np.radians(6.))
            face_ok=current_body is not None and current_body['height_m']==body['height_m']
            if position_ok and axis_ok and face_ok:
                break
            actor.log('PLAN_SOURCE_REJECTED_REOBSERVE',current_packet,planning_round=planning_round,body_before=body,body_now=current_body)
            if planning_round==2:return 'CAMERA_TARGET_CHANGED_DURING_PLANNING'
            refreshed=[]
            for _ in range(4):
                packet=bridge.observe('relocalize_before_plan');fit=bridge.compute(lambda:locate(packet,actor.cal))
                if fit is not None:refreshed.append(fit)
                bridge.wait(.12,'relocalize_before_plan',None)
            if len(refreshed)<3:return 'CURRENT_TARGET_NOT_RELOCALIZED'
            if np.ptp(np.asarray([x['center_m'] for x in refreshed[-3:]]),axis=0).max()>.003:return 'CURRENT_TARGET_NOT_STABLE'
            body=refreshed[-1]
            actor.log('TARGET_RELOCALIZED_BEFORE_PLAN',packet,attempt=attempt,body=body)
        actor.log('CAMERA_DERIVED_GRASP_PLAN',current_packet,attempt=attempt,plan=plan,planning_round=planning_round)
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
        seen_table=sum(resting_on_table(x['surface']) for x in after)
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
                if resting_on_table(visible):on_table.append(visible)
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
            confirmation=confirm_table_target(bridge,actor)
            if confirmation is None:return 'HOLD_LOSS_NOT_CONFIRMED_ON_TABLE'
            packet,current=confirmation
            actor.log('DROPPED_OBJECT_REFOUND_ON_OPEN_TABLE',packet,attempt=attempt,body=current)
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
        final=[];classification_frame_ids=[]
        for _ in range(8):
            packet=bridge.observe('verify_task');classification_frame_ids.append(packet.meta['frame_id']);current=bridge.compute(lambda:locate(packet,actor.cal))
            if current:final.append((packet,current))
            else:final=[]
            bridge.wait(.15,'verify_task',None)
        state,details=bridge.compute(lambda:evaluate_placement([body for _,body in final],goal_bounds))
        details['classification_frame_ids']=classification_frame_ids
        source_packet,current=final[-1] if final else (packet,None)
        actor.log('PLACEMENT_VISUAL_STATE',source_packet,attempt=attempt,state=state,details=details)
        if state=='SUCCESS':
            actor.log('TASK_COMPLETE_FROM_WRIST_RGBD',source_packet,attempts=attempt+1,centers_m=details['centers_m'])
            return 'SUCCESS'
        if state=='MISPLACED':
            actor.log('MISPLACEMENT_CONFIRMED_FROM_WRIST_RGBD',source_packet,attempt=attempt,body=current,goal_bounds_xy_m=goal_bounds.tolist(),details=details)
            if attempt>=2:return 'PLACEMENT_RETRY_LIMIT_REACHED'
            actor.log('PLACEMENT_REGRASP_REQUESTED',source_packet,attempt=attempt,body=current)
            # Revisit the observed destination workcell, never the old pickup
            # coordinate. Fresh images after opening determine the next grasp.
            discovery_pose=goal_view
            bridge.next_attempt();continue
        actor.log('PLACEMENT_OBSERVATION_INSUFFICIENT',source_packet,attempt=attempt,details=details)
        return 'PLACEMENT_STATE_UNKNOWN'
    return 'RETRY_LIMIT_REACHED'
