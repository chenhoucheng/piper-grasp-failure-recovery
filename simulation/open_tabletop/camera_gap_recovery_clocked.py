"""Camera availability recovery using a controller deadline and q freshness.

The old source-clock event payload and helper remain sealed in their module.
This version names source and controller timestamps separately.
"""
from simulation.open_tabletop.controller_recovery_clock import ControllerBudget,RecoveryClockError
from simulation.open_tabletop.carry_scene_perception import hand_signature,matches_hand
from simulation.open_tabletop.transport_freshness import FreshSourceGate

def recover_camera_clocked(bridge,actor,gap):
    start=getattr(gap,'hold_controller_time_ns',None)
    if type(start)is not int:raise RecoveryClockError('MISSING_CONTROLLER_HOLD_EPOCH')
    budget=ControllerBudget(start);packet=gap.packet;trigger=hand_signature(packet,actor.rois);gate=FreshSourceGate(trigger)
    actor.log('CAMERA_GAP_HOLD_STARTED_CLOCKED',packet,trigger=trigger,hold_joint_feedback=gap.joint_feedback,
        hold_start_ns=start,decision_time_ns=bridge.controller_time_ns(),hold_joint_source_ns=gap.joint_feedback['time_ns'],
        deadline_ns=budget.deadline_ns,clock_semantics='controller_monotonic_ns',failure_confirmed=False)
    samples=[];matches=scene=0;state='CAMERA_GAP_UNKNOWN';bridge.recovery_deadline_ns=budget.deadline_ns
    try:
        for _ in range(24):
            bridge.joint_feedback()
            if budget.remaining_ns(bridge.controller_time_ns())<=0:break
            candidate=bridge.await_camera_frame_clocked(budget.deadline_ns)
            if candidate is None:break
            packet=candidate
            signature,complete=bridge.compute_camera_signature_clocked(lambda:hand_signature(packet,actor.rois),budget.deadline_ns)
            if not complete:break
            fresh=gate.accept(signature);stable,details=matches_hand(signature,actor.hand_reference);feedback=bridge.joint_feedback()
            now=bridge.controller_time_ns();within=now<=budget.deadline_ns;budget.remaining_ns(now)
            matches=matches+1 if fresh and stable and within else 0
            available=fresh and within and signature['scene_rgb_contrast']>=5. and signature['scene_depth_fraction']>=.25
            scene=scene+1 if available else 0
            samples.append(dict(signature=signature,fresh=fresh,stable=stable,details=details,within_budget=within,
                decision_time_ns=now,decision_joint_source_ns=feedback['time_ns']))
            if matches>=3:state='RESUME';break
            if scene>=3:state='SEEK_TABLE';break
        feedback=bridge.joint_feedback();now=bridge.controller_time_ns();budget.remaining_ns(now)
        actor.log('CAMERA_GAP_RECOVERY_DECISION_CLOCKED',packet,state=state,samples=samples,reference=actor.hand_reference,trigger=trigger,
            decision_time_ns=now,decision_joint_source_ns=feedback['time_ns'],hold_start_ns=start,hold_joint_source_ns=gap.joint_feedback['time_ns'],
            budget_ns=budget.budget_ns,deadline_ns=budget.deadline_ns,clock_semantics='controller_monotonic_ns',failure_confirmed=False)
        if state!='CAMERA_GAP_UNKNOWN':bridge.release_camera_hold();actor.transport_bad=0;actor.transport_pause=None
        return state,packet
    finally:bridge.recovery_deadline_ns=None
