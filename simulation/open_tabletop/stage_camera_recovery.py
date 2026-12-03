"""Stage-aware recovery using delivered images and measured arm-angle metadata."""
import numpy as np
from simulation.open_tabletop.camera_gap_recovery import CameraStreamGap
from simulation.open_tabletop.carry_scene_perception import hand_signature, hand_reference, matches_hand
from simulation.open_tabletop.transport_freshness import FreshSourceGate
from simulation.open_tabletop.active_table_observation import stable_target
from simulation.open_tabletop.recovery_perception import locate_box, TABLE_Z
from simulation.open_tabletop.placement_reobservation import observe_placement


class StageCameraUnknown(RuntimeError): pass


def recover_stage(bridge, actor, gap, mode, gripper_command, reference=None):
    packet=gap.packet;trigger=hand_signature(packet,actor.rois);gate=FreshSourceGate(trigger)
    start=gap.joint_feedback['time_ns'];deadline=start+5_000_000_000;hold_id=gap.joint_feedback['hold_id']
    actor.log('STAGE_CAMERA_GAP_STARTED',packet,hold_id=hold_id,mode=mode,hold_start_ns=start,
              hold_joint_feedback=gap.joint_feedback,commanded_gripper_m=gripper_command,reference=reference,
              reason='camera availability uncertainty; no grasp or placement outcome inferred')
    samples=[];recent=[];pairs=[];streak=0;state='STAGE_CAMERA_GAP_UNKNOWN';body=None
    for _ in range(24):
        remaining=deadline-bridge.joint_feedback()['time_ns']
        if remaining<=0:break
        candidate=bridge.await_camera_frame(remaining/1e9)
        if candidate is None:break
        packet=candidate
        signature,current=bridge.compute(lambda:(hand_signature(packet,actor.rois),
            locate_box(packet,actor.cal) if mode in ['APPROACH','PLACEMENT_REVIEW'] else None))
        fresh=gate.accept(signature);now=bridge.joint_feedback()['time_ns'];within=now<=deadline
        eligible=fresh and within
        stable,details=matches_hand(signature,reference) if mode=='LIFT' else (False,{})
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
        elif mode=='LIFT':
            streak=streak+1 if eligible and stable else 0;ready=streak>=3
        elif mode=='RELEASE':
            available=eligible and signature['scene_rgb_contrast']>=5. and signature['fingers']['valid']
            streak=streak+1 if available else 0;ready=streak>=3
        else:raise ValueError(mode)
        samples.append(dict(signature=signature,body=current,fresh=fresh,within_budget=within,
            decision_joint_ns=now,stable=stable,details=details,candidate_reference=candidate_reference))
        if ready:
            state=dict(APPROACH='REPLAN_APPROACH',CLOSE='REVERIFY_CLOSURE',LIFT='REVERIFY_LIFT',
                       RELEASE='RECHECK_PLACEMENT',PLACEMENT_REVIEW='RESTART_PLACEMENT_CHECK')[mode]
            break
        if not within:break
    now=bridge.joint_feedback()['time_ns']
    actor.log('STAGE_CAMERA_GAP_DECISION',packet,hold_id=hold_id,mode=mode,state=state,samples=samples,
        trigger=trigger,reference=reference,body=body,hold_start_ns=start,decision_time_ns=now,budget_ns=5_000_000_000,
        commanded_gripper_m=gripper_command)
    if state=='STAGE_CAMERA_GAP_UNKNOWN':raise StageCameraUnknown(mode)
    bridge.release_camera_hold()
    return packet,body


def grip_with_stage_gap(bridge,actor,command,seconds,phase,mode):
    start=bridge.joint_feedback()['time_ns'];end=start+round(seconds*1e9);issued=False
    for _ in range(4):
        try:
            if not issued:
                issued=True;bridge.grip(command,seconds,phase,None)
            else:
                remaining=(end-bridge.joint_feedback()['time_ns'])/1e9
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
                      decision_time_ns=bridge.joint_feedback()['time_ns'],discard_prior_partial_window=True)
    raise StageCameraUnknown('repeated_placement_review_gaps')
