"""Stage-aware recovery using delivered images and measured arm-angle metadata."""
import numpy as np
from simulation.open_tabletop.camera_gap_recovery import CameraStreamGap
from simulation.open_tabletop.carry_scene_perception import hand_signature, hand_reference, matches_hand
from simulation.open_tabletop.transport_freshness import FreshSourceGate
from simulation.open_tabletop.active_table_observation import stable_target
from simulation.open_tabletop.recovery_perception import locate_box, TABLE_Z
from simulation.open_tabletop.placement_reobservation import observe_placement


from simulation.open_tabletop.stage_camera_recovery import StageCameraUnknown


def recover_stage(bridge, actor, gap, mode, gripper_command, reference=None):
    bridge.recovery_deadline_ns=gap.hold_controller_time_ns+5_000_000_000
    packet=gap.packet;trigger=hand_signature(packet,actor.rois);gate=FreshSourceGate(trigger)
    start=gap.hold_controller_time_ns;deadline=start+5_000_000_000;hold_id=gap.joint_feedback['hold_id']
    actor.log('STAGE_CAMERA_GAP_STARTED',packet,hold_id=hold_id,mode=mode,hold_start_ns=start,
              hold_joint_feedback=gap.joint_feedback,commanded_gripper_m=gripper_command,reference=reference,
              reason='camera availability uncertainty; no grasp or placement outcome inferred')
    samples=[];recent=[];pairs=[];streak=0;state='STAGE_CAMERA_GAP_UNKNOWN';body=None
    for _ in range(24):
        bridge.joint_feedback();remaining=deadline-bridge.controller_time_ns()
        if remaining<=0:break
        candidate=bridge.await_camera_frame_clocked(deadline)
        if candidate is None:break
        packet=candidate
        value,complete=bridge.compute_camera_signature_clocked(lambda:(hand_signature(packet,actor.rois),
            locate_box(packet,actor.cal) if mode in ['APPROACH','PLACEMENT_REVIEW'] else None),deadline)
        if not complete:break
        signature,current=value
        fresh=gate.accept(signature);feedback=bridge.joint_feedback();now=bridge.controller_time_ns();within=now<=deadline
        eligible=fresh and within
        stable,details=matches_hand(signature,reference) if mode in ['LIFT','LOWERING'] else (False,{})
        candidate_reference=None
        if mode in ['APPROACH','PLACEMENT_REVIEW']:
            if eligible and current is not None and abs(current['bottom_z_m']-TABLE_Z)<=.004:pairs.append((packet,current))
            else:pairs=[]
            found=stable_target(pairs)
            ready=found is not None
            if ready:body=found[1]
        elif mode=='CLOSE':
            if eligible and signature['usable']:recent.append(signature)
            else:recent=[]
            candidate_reference=hand_reference(recent);ready=candidate_reference is not None
        elif mode in ['LIFT','LOWERING']:
            streak=streak+1 if eligible and stable else 0;ready=streak>=3
        elif mode in ['RELEASE','DESCENT']:
            available=eligible and signature['scene_rgb_contrast']>=5. and signature['fingers']['valid']
            streak=streak+1 if available else 0;ready=streak>=3
        else:raise ValueError(mode)
        samples.append(dict(signature=signature,body=current,fresh=fresh,within_budget=within,
            decision_time_ns=now,decision_joint_source_ns=feedback['time_ns'],stable=stable,details=details,candidate_reference=candidate_reference))
        if ready:
            state=dict(APPROACH='REPLAN_APPROACH',CLOSE='REVERIFY_CLOSURE',LIFT='REVERIFY_LIFT',
                       RELEASE='RECHECK_PLACEMENT',PLACEMENT_REVIEW='RESTART_PLACEMENT_CHECK',DESCENT='RETRACT_OPEN_FOR_RGBD',LOWERING='RESUME_LOWERING_CLOSED')[mode]
            break
        if not within:break
    bridge.joint_feedback();now=bridge.controller_time_ns()
    actor.log('STAGE_CAMERA_GAP_DECISION',packet,hold_id=hold_id,mode=mode,state=state,samples=samples,
        trigger=trigger,reference=reference,body=body,hold_start_ns=start,decision_time_ns=now,budget_ns=5_000_000_000,
        commanded_gripper_m=gripper_command)
    if state=='STAGE_CAMERA_GAP_UNKNOWN':raise StageCameraUnknown(mode)
    bridge.release_camera_hold()
    return packet,body


def grip_with_stage_gap(bridge,actor,command,seconds,phase,mode):
    bridge.joint_feedback();start=bridge.controller_time_ns();end=start+round(seconds*1e9);issued=False
    for _ in range(4):
        try:
            if not issued:
                issued=True;bridge.grip(command,seconds,phase,None)
            else:
                bridge.joint_feedback();remaining=(end-bridge.controller_time_ns())/1e9
                if remaining>0:bridge.wait(remaining,phase,None)
            return
        except CameraStreamGap as gap:
            recover_stage(bridge,actor,gap,mode,command)
    raise StageCameraUnknown('repeated_gripper_dwell_gaps')


def lift_with_stage_gap(bridge,actor,goal,body,rotation,candidate_reference):
    source=None
    for _ in range(4):
        try:
            if source is not None:
                goal=bridge.compute(lambda:actor.at_point(body['center_m'][:2],body['center_m'][2]+.078,rotation,source.q_deg))
                actor.log('STAGE_MOTION_REPLANNED',source,phase='test_lift',q_seed_deg=source.q_deg.tolist(),
                          purpose='finish limited lift test; holding still requires original five-sample verification')
            return bridge.move(goal,'test_lift',None)
        except CameraStreamGap as gap:
            source,_=recover_stage(bridge,actor,gap,'LIFT',0.,candidate_reference)
    raise StageCameraUnknown('repeated_lift_gaps')


def placement_with_stage_gap(bridge,actor,bounds,attempt):
    for _ in range(4):
        try:return observe_placement(bridge,actor,bounds,attempt)
        except CameraStreamGap as gap:
            packet,_=recover_stage(bridge,actor,gap,'PLACEMENT_REVIEW',.035)
            actor.log('PLACEMENT_HISTORY_RESET_AFTER_CAMERA_GAP',packet,
                      decision_time_ns=bridge.controller_time_ns(),discard_prior_partial_window=True)
    raise StageCameraUnknown('repeated_placement_review_gaps')


class RestartPickup(RuntimeError):
    def __init__(self,packet,body):
        super().__init__('FRESH_PICKUP_REPLAN_REQUIRED');self.packet=packet;self.body=body


def descend_with_gap(bridge,actor,goal,approach_anchor,observation_anchor):
    try:return bridge.move(goal,'descend',None)
    except CameraStreamGap as gap:
        packet,_=recover_stage(bridge,actor,gap,'DESCENT',.035)
        actor.log('DESCENT_RETRACTION_STARTED',packet,decision_time_ns=bridge.controller_time_ns(),
            anchor_frame_ids=[approach_anchor.meta['frame_id'],observation_anchor.meta['frame_id']],
            anchor_q_deg=[approach_anchor.q_deg.tolist(),observation_anchor.q_deg.tolist()],
            scope='reverse previously traversed open-grip route in the fixed workcell; no new grasp authorization')
        bridge.move(approach_anchor.q_deg,'descent_retract_to_approach',None)
        bridge.move(observation_anchor.q_deg,'descent_retract_to_observation',None)
        gate=FreshSourceGate(hand_signature(packet,actor.rois));pairs=[]
        for _ in range(6):
            packet=bridge.observe('descent_table_relocalize')
            signature,body=bridge.compute(lambda:(hand_signature(packet,actor.rois),locate_box(packet,actor.cal)))
            fresh=gate.accept(signature)
            if fresh and body is not None and abs(body['bottom_z_m']-TABLE_Z)<=.004:pairs.append((packet,body))
            else:pairs=[]
            found=stable_target(pairs)
            if found:
                packet,body=found
                actor.log('DESCENT_TABLE_RELOCALIZED',packet,body=body,
                    source_frame_ids=[p.meta['frame_id'] for p,_ in pairs[-3:]],
                    decision_time_ns=bridge.controller_time_ns())
                raise RestartPickup(packet,body)
            bridge.wait(.12,'descent_table_relocalize',None)
        raise StageCameraUnknown('descent_table_not_relocalized')


def authorize_release(bridge,actor,trigger):
    gate=FreshSourceGate(hand_signature(trigger,actor.rois));samples=[];streak=0
    for _ in range(8):
        packet=bridge.observe('lower_release_reconfirm')
        signature=bridge.compute(lambda:hand_signature(packet,actor.rois))
        fresh=gate.accept(signature);stable,details=matches_hand(signature,actor.hand_reference)
        streak=streak+1 if fresh and stable else 0
        samples.append(dict(signature=signature,fresh=fresh,stable=stable,details=details))
        if streak>=3:
            actor.log('LOWER_RELEASE_AUTHORIZED_FROM_FRESH_RGB',packet,samples=samples,
                reference=actor.hand_reference,trigger=hand_signature(trigger,actor.rois),
                decision_time_ns=bridge.controller_time_ns(),holding_confirmed_before_release=True)
            return
        bridge.wait(.12,'lower_release_reconfirm',None)
    actor.log('LOWER_RELEASE_RELATION_UNKNOWN',packet,samples=samples,
              decision_time_ns=bridge.controller_time_ns())
    raise StageCameraUnknown('lowering_release_not_authorized')


def lower_with_gap(bridge,actor,goal,xy,rotation):
    source=None;had_gap=False
    for _ in range(4):
        try:
            if source is not None:
                goal=bridge.compute(lambda:actor.at_point(xy,.040,rotation,source.q_deg))
                actor.log('LOWERING_REPLANNED_FROM_FRESH_Q',source,
                    decision_time_ns=bridge.controller_time_ns(),q_seed_deg=source.q_deg.tolist())
            bridge.move(goal,'place_lowering',actor.monitor)
            if not actor.held:raise StageCameraUnknown('lowering_visual_hold_loss')
            if had_gap:authorize_release(bridge,actor,source)
            return
        except CameraStreamGap as gap:
            source,_=recover_stage(bridge,actor,gap,'LOWERING',0.,actor.hand_reference)
            had_gap=True
    raise StageCameraUnknown('repeated_lowering_gaps')
