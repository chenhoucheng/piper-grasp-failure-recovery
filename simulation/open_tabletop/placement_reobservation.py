"""Bounded fresh RGB-D placement observations; UNKNOWN never commands a regrasp."""
from simulation.open_tabletop.placement_decision import evaluate_placement
from simulation.open_tabletop.recovery_perception import locate_box


def observe_placement(bridge,actor,goal_bounds,attempt):
    seen=set();previous_sequence=-1;previous_time=-1;session=None
    for round_index in range(3):
        if round_index:
            actor.log('PLACEMENT_REOBSERVATION_STARTED',packet,attempt=attempt,round_index=round_index,
                      strategy='hold the current observation pose; collect fresh frames; no motion or grip command')
            bridge.wait(.3,'placement_visibility_wait',None)
        pairs=[];frame_ids=[];rejected=[]
        phase='verify_task' if round_index==0 else 'placement_reobserve'
        for _ in range(8):
            packet=bridge.observe(phase);meta=packet.meta;frame_ids.append(meta['frame_id'])
            valid=(meta['frame_id'] not in seen and meta['sequence']>previous_sequence
                   and meta['rgb_time_ns']>previous_time and (session is None or meta['session_id']==session))
            if valid:
                # Explicit samples may skip background frames; their time gap
                # must still be bounded. A gap resets the evidence streak.
                if previous_time>=0 and meta['rgb_time_ns']-previous_time>600_000_000:pairs=[]
                seen.add(meta['frame_id']);previous_sequence=meta['sequence'];previous_time=meta['rgb_time_ns'];session=meta['session_id']
                body=bridge.compute(lambda:locate_box(packet,actor.cal))
                if body is not None:pairs.append((packet,body))
                else:pairs=[]
            else:
                pairs=[];rejected.append(meta['frame_id'])
                actor.log('PLACEMENT_OBSERVATION_SOURCE_REJECTED',packet,attempt=attempt,round_index=round_index)
            bridge.wait(.15,phase,None)
        state,details=bridge.compute(lambda:evaluate_placement([body for _,body in pairs],goal_bounds))
        details.update(classification_frame_ids=frame_ids,rejected_frame_ids=rejected,round_index=round_index,
                       valid_tail_frame_ids=[p.meta['frame_id'] for p,_ in pairs],observation_only=True)
        actor.log('PLACEMENT_VISUAL_STATE',packet,attempt=attempt,state=state,details=details)
        if state!='UNKNOWN':
            source,current=pairs[-1]
            if round_index:
                actor.log('VISIBILITY_RECOVERED_FROM_FRESH_RGBD',source,attempt=attempt,round_index=round_index,
                          placement_state=state,valid_tail_frame_ids=details['valid_tail_frame_ids'])
            return state,details,source,current
        actor.log('PLACEMENT_OBSERVATION_INSUFFICIENT',packet,attempt=attempt,round_index=round_index,details=details)
    actor.log('PLACEMENT_VISIBILITY_BUDGET_EXHAUSTED',packet,attempt=attempt,rounds=3)
    return 'UNKNOWN',details,packet,None
