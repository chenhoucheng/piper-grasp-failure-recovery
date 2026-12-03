"""Bounded camera-availability recovery from packets and fresh measured q6 only."""
from simulation.open_tabletop.carry_scene_perception import hand_signature, matches_hand
from simulation.open_tabletop.transport_freshness import FreshSourceGate
from simulation.open_tabletop.transport_fresh_reobservation import reconfirm_transport


class CameraStreamGap(RuntimeError):
    def __init__(self, packet, joint_feedback):
        super().__init__('CAMERA_SOURCE_AGE_EXCEEDED')
        self.packet = packet
        self.joint_feedback = joint_feedback


def recover_camera(bridge, actor, gap):
    packet = gap.packet
    trigger = hand_signature(packet, actor.rois)
    gate = FreshSourceGate(trigger)
    deadline = gap.joint_feedback['time_ns'] + 5_000_000_000
    actor.log('CAMERA_GAP_HOLD_STARTED', packet, trigger=trigger,
              hold_joint_feedback=gap.joint_feedback, hold_start_ns=gap.joint_feedback['time_ns'],
              reason='source age exceeded; availability uncertainty is not confirmed slip')
    samples = []; matches = scene = 0; state = 'CAMERA_GAP_UNKNOWN'
    for _ in range(24):
        feedback = bridge.joint_feedback()
        remaining = deadline - feedback['time_ns']
        if remaining <= 0: break
        candidate = bridge.await_camera_frame(remaining / 1e9)
        if candidate is None: break
        packet = candidate
        signature = bridge.compute(lambda: hand_signature(packet, actor.rois))
        fresh = gate.accept(signature)
        stable, details = matches_hand(signature, actor.hand_reference)
        feedback = bridge.joint_feedback()
        within = feedback['time_ns'] <= deadline
        matches = matches + 1 if fresh and stable and within else 0
        available = fresh and within and signature['scene_rgb_contrast'] >= 5. and signature['scene_depth_fraction'] >= .25
        scene = scene + 1 if available else 0
        samples.append(dict(signature=signature, fresh=fresh, stable=stable, details=details,
                            within_budget=within, decision_joint_ns=feedback['time_ns']))
        if matches >= 3: state = 'RESUME'; break
        if scene >= 3: state = 'SEEK_TABLE'; break
        if not within: break
    feedback = bridge.joint_feedback()
    actor.log('CAMERA_GAP_RECOVERY_DECISION', packet, state=state, samples=samples,
              reference=actor.hand_reference, trigger=trigger, decision_time_ns=feedback['time_ns'],
              hold_start_ns=gap.joint_feedback['time_ns'], budget_ns=5_000_000_000)
    if state != 'CAMERA_GAP_UNKNOWN':
        bridge.release_camera_hold()
        actor.transport_bad = 0; actor.transport_pause = None
    return state, packet


def guarded_transport(bridge, actor, xy, rotation, initial_q):
    from simulation.open_tabletop.actor import image_features
    q = initial_q
    for pause in range(4):
        try:
            goal = bridge.compute(lambda: actor.at_point(xy, .11, rotation, q), actor.transport_monitor)
            interrupted = actor.transport_pause is not None
            if not interrupted: interrupted = bridge.move(goal, 'transport', actor.transport_monitor)
            if not interrupted: return 'ARRIVED', goal
            state, packet = reconfirm_transport(bridge, actor)
            reason = 'TRANSPORT_PATH_REPLANNED_AFTER_RECONFIRMATION'
        except CameraStreamGap as gap:
            state, packet = recover_camera(bridge, actor, gap)
            reason = 'TRANSPORT_PATH_REPLANNED_AFTER_CAMERA_GAP'
        if state != 'RESUME': return state, None
        if pause >= 3: return 'UNKNOWN', None
        q = packet.q_deg; actor.baseline = image_features(packet)
        actor.log(reason, packet, target_xy_m=list(xy), q_source='fresh six measured arm angles',
                  next_segment_height_m=.11)
    return 'UNKNOWN', None
