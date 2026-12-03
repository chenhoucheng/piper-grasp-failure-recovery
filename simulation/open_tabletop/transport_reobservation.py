"""Bounded same-pose fresh RGB reconfirmation, preserving the closed grip."""
from simulation.open_tabletop.carry_perception import hand_signature,matches_hand


def reconfirm_transport(bridge,actor):
    trigger=actor.transport_pause;previous=trigger;matches=0;scene=0;samples=[]
    actor.log('TRANSPORT_REOBSERVATION_STARTED',bridge.observe('transport_pause_start'),trigger=trigger)
    for _ in range(24):
        packet=bridge.observe('transport_reobserve')
        signature=bridge.compute(lambda:hand_signature(packet,actor.rois))
        fresh=(signature['session_id']==trigger['session_id'] and signature['sequence']>previous['sequence']
            and 0<signature['time_ns']-previous['time_ns']<=600_000_000
            and signature['frame_id']!=previous['frame_id'])
        stable,details=matches_hand(signature,actor.hand_reference)
        matches=matches+1 if fresh and stable else 0
        available=fresh and signature['fingers']['valid'] and signature['scene_depth_fraction']>=.25
        scene=scene+1 if available else 0
        samples.append(dict(signature=signature,fresh=fresh,stable=stable,details=details))
        previous=signature
        state='RESUME' if matches>=3 else 'SEEK_TABLE' if scene>=3 else None
        if state is not None:
            actor.log('TRANSPORT_REOBSERVATION_DECISION',packet,state=state,samples=samples,
                reference=actor.hand_reference,trigger=trigger)
            actor.transport_bad=0;actor.transport_pause=None
            return state,packet
        bridge.wait(.12,'transport_reobserve',None)
    actor.log('TRANSPORT_REOBSERVATION_DECISION',packet,state='UNKNOWN',samples=samples,
        reference=actor.hand_reference,trigger=trigger)
    return 'UNKNOWN',packet


def guarded_transport(bridge,actor,xy,rotation,initial_q):
    from simulation.open_tabletop.actor import image_features
    from simulation.open_tabletop.carry_perception import matches_hand,hand_signature
    q=initial_q
    for pause in range(4):
        goal=bridge.compute(lambda:actor.at_point(xy,.11,rotation,q),actor.transport_monitor)
        interrupted=actor.transport_pause is not None
        if not interrupted:interrupted=bridge.move(goal,'transport',actor.transport_monitor)
        if not interrupted:return 'ARRIVED',goal
        state,packet=reconfirm_transport(bridge,actor)
        if state!='RESUME':return state,None
        if pause>=3:return 'UNKNOWN',None
        q=packet.q_deg;actor.baseline=image_features(packet)
        actor.log('TRANSPORT_PATH_REPLANNED_AFTER_RECONFIRMATION',packet,target_xy_m=list(xy),
            q_source='fresh six measured arm angles',next_segment_height_m=.11)
    return 'UNKNOWN',None
