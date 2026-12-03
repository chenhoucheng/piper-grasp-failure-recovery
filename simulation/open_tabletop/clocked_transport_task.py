"""Full-task transport routing to controller-clock camera recovery."""
from simulation.open_tabletop.camera_gap_recovery import CameraStreamGap
from simulation.open_tabletop.camera_gap_recovery_clocked import recover_camera_clocked as recover_camera
from simulation.open_tabletop.transport_fresh_reobservation import reconfirm_transport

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
