"""Transport interruption is uncertainty; table RGB-D must confirm any drop."""
from simulation.open_tabletop.recovery_actor import RecoveryActor
from simulation.open_tabletop.carry_scene_perception import hand_signature,matches_hand


class TransportActor(RecoveryActor):
    def __init__(self,cal,rois):
        super().__init__(cal);self.rois=rois;self.hand_reference=None;self.transport_bad=0;self.transport_pause=None

    def transport_monitor(self,packet):
        if not self.held:return False
        signature=hand_signature(packet,self.rois);stable,details=matches_hand(signature,self.hand_reference)
        self.transport_bad=0 if stable else self.transport_bad+1
        if self.transport_bad<3:return False
        self.transport_pause=dict(frame_id=packet.meta['frame_id'],time_ns=packet.meta['rgb_time_ns'],
            sequence=packet.meta['sequence'],session_id=packet.meta['session_id'])
        self.log('TRANSPORT_OBSERVATION_PAUSE_REQUESTED',packet,signature=signature,details=details,
            reason='three consecutive insufficient or changed RGB relations; loss not yet confirmed')
        return True
