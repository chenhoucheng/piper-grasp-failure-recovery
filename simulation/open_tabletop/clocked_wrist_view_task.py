"""Versioned bounded current-roll placement observation on the full task.
Transport RGB uncertainty pauses the path before closed-grip table confirmation.
"""
import numpy as np
from simulation.open_tabletop.wrist_view_selection import select_view
from simulation.open_tabletop.actor import SURVEY,image_features,goal_from_rgbd
from simulation.open_tabletop.active_table_observation import confirm_table_target
from simulation.open_tabletop.placement_reobservation import observe_placement
from simulation.open_tabletop.carry_scene_perception import hand_signature,hand_reference
from simulation.open_tabletop.transport_fresh_reobservation import reconfirm_transport
from simulation.open_tabletop.clocked_transport_task import guarded_transport,CameraStreamGap
from simulation.open_tabletop.clocked_stage_recovery import recover_stage,StageCameraUnknown,grip_with_stage_gap,lift_with_stage_gap,placement_with_stage_gap
from simulation.open_tabletop.recovery_perception import locate_box as locate,footprint,TABLE_Z
from simulation.open_tabletop.clocked_stage_recovery import descend_with_gap,RestartPickup,lower_with_gap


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
        for descent_round in range(2):
            for approach_round in range(3):
                try:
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
                    observation_anchor=current_packet
                    bridge.move(plan['goals']['approach'],'approach',None)
                    break
                except CameraStreamGap as gap:
                    packet,body=recover_stage(bridge,actor,gap,'APPROACH',.035)
                    actor.log('APPROACH_REPLAN_FROM_FRESH_TABLE',packet,body=body,q_seed_deg=packet.q_deg.tolist())
            else:raise StageCameraUnknown('approach_replan_budget')
            approach_anchor=bridge.observe('pre_descent_anchor')
            try:
                descend_with_gap(bridge,actor,plan['goals']['grasp'],approach_anchor,observation_anchor)
            except RestartPickup as restart:
                packet=restart.packet;body=restart.body
                continue
            break
        else:raise StageCameraUnknown('descent_restart_budget')
        grip_with_stage_gap(bridge,actor,0.,2.,'close','CLOSE')
        candidates=[]
        for _ in range(3):
            baseline_packet=bridge.observe('prelift')
            candidates.append(bridge.compute(lambda:hand_signature(baseline_packet,actor.rois)))
            bridge.wait(.12,'prelift',None)
        candidate_reference=hand_reference(candidates)
        if candidate_reference is None:return 'PRELIFT_CANDIDATE_UNRESOLVED'
        actor.log('PRELIFT_RGB_CANDIDATE_REFERENCE',baseline_packet,reference=candidate_reference,
                  holding_confirmed=False,purpose='limited lift test only')
        baseline=bridge.compute(lambda:image_features(baseline_packet))
        actor.log('PRELIFT_RGB_BASELINE',baseline_packet,features=baseline)
        lift_with_stage_gap(bridge,actor,plan['goals']['lift'],body,np.array(plan['rotation']),candidate_reference)
        after=[]
        for _ in range(5):
            packet=bridge.observe('verify_lift');feature,signature=bridge.compute(lambda:(image_features(packet),hand_signature(packet,actor.rois)));surface=bridge.compute(lambda:locate(packet,actor.cal))
            shift=float(np.linalg.norm(np.asarray(feature['uv'])-baseline['uv'])) if feature['visible'] and baseline['visible'] else None
            after.append(dict(feature=feature,shift=shift,surface=surface,hand_signature=signature))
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
        actor.hand_reference=hand_reference([x['hand_signature'] for x in after])
        if actor.hand_reference is None:return 'RGB_FINGER_HOLD_REFERENCE_UNRESOLVED'
        actor.held=True;actor.baseline=after[-1]['feature'];actor.transport_bad=0;actor.transport_pause=None
        actor.log('HOLDING_FROM_RGB_AND_Q_LIFT',packet,attempt=attempt,hand_reference=actor.hand_reference)
        bridge.wait(1.,'held_check',actor.transport_monitor)
        if actor.transport_pause is not None:
            state,packet=reconfirm_transport(bridge,actor)
        else:state='RESUME'
        rotation=np.array(plan['rotation']);midxy=(np.array(body['center_m'][:2])+goal)/2
        if state=='RESUME':state,_=guarded_transport(bridge,actor,midxy,rotation,packet.q_deg)
        if state=='ARRIVED':
            current_q=bridge.observe('transport_goal').q_deg
            state,top=guarded_transport(bridge,actor,goal,rotation,current_q)
        if state=='CAMERA_GAP_UNKNOWN':return 'CAMERA_GAP_UNKNOWN'
        if state=='UNKNOWN':return 'TRANSPORT_STATE_UNKNOWN'
        if state=='SEEK_TABLE':
            packet=bridge.observe('freeze')
            actor.log('VISUAL_HOLD_LOSS_CANDIDATE',packet,attempt=attempt,
                reason='fresh scene restored but object/finger relation not reconfirmed; table confirmation required')
            actor.log('STOP_AND_REOBSERVE_AFTER_HOLD_LOSS',packet,attempt=attempt)
            bridge.move(SURVEY,'recovery_search',None)
            confirmation=confirm_table_target(bridge,actor)
            if confirmation is None:return 'HOLD_LOSS_NOT_CONFIRMED_ON_TABLE'
            packet,current=confirmation
            actor.log('DROPPED_OBJECT_REFOUND_ON_OPEN_TABLE',packet,attempt=attempt,body=current)
            actor.held=False;bridge.next_attempt();continue
        if state!='ARRIVED':return 'TRANSPORT_UNRESOLVED'
        current_q=bridge.observe('preplace').q_deg
        # A low hover release avoids relying on unobserved contact/force to seat
        # a tilted grasp. The object settles under gravity and must subsequently
        # pass the same RGB-D placement check. This is not precision insertion.
        down=bridge.compute(lambda:actor.at_point(goal,.040,rotation,current_q),actor.monitor)
        if not actor.held:return 'HOLD_LOSS_DURING_PLACEMENT_PLANNING'
        actor.log('LOW_HOVER_PLACEMENT_PLAN',bridge.observe('place_plan'),tool_point_height_m=.040)
        lower_with_gap(bridge,actor,down,goal,rotation)
        if not actor.held:return 'HOLD_LOSS_DURING_PLACEMENT'
        actor.held=False;grip_with_stage_gap(bridge,actor,.035,1.5,'release','RELEASE')
        bridge.move(top,'retreat',None)
        selected_view=select_view(bridge,actor,goal_view,goal_bounds)
        bridge.move(selected_view,'final_observation',None)
        state,details,source_packet,current=placement_with_stage_gap(bridge,actor,goal_bounds,attempt)
        if state=='SUCCESS':
            actor.log('TASK_COMPLETE_FROM_WRIST_RGBD',source_packet,attempts=attempt+1,centers_m=details['centers_m'])
            return 'SUCCESS'
        if state=='MISPLACED':
            actor.log('MISPLACEMENT_CONFIRMED_FROM_WRIST_RGBD',source_packet,attempt=attempt,body=current,goal_bounds_xy_m=goal_bounds.tolist(),details=details)
            if attempt>=2:return 'PLACEMENT_RETRY_LIMIT_REACHED'
            actor.log('PLACEMENT_REGRASP_REQUESTED',source_packet,attempt=attempt,body=current)
            # Revisit the observed destination workcell, never the old pickup
            # coordinate. Fresh images after opening determine the next grasp.
            discovery_pose=selected_view
            bridge.next_attempt();continue
        return 'PLACEMENT_STATE_UNKNOWN'
    return 'RETRY_LIMIT_REACHED'
