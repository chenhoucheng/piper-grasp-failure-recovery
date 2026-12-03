"""Monotone source high-water marks; rejected packets never rewind evidence time."""
class FreshSourceGate:
    def __init__(self,trigger,max_gap_ns=600_000_000):
        self.session=trigger['session_id'];self.sequence=trigger['sequence'];self.time_ns=trigger['time_ns']
        self.seen={trigger['frame_id']};self.max_gap_ns=max_gap_ns

    def accept(self,signature):
        if signature['session_id']!=self.session:return False
        if signature['frame_id'] in self.seen:return False
        if signature['sequence']<=self.sequence or signature['time_ns']<=self.time_ns:return False
        gap=signature['time_ns']-self.time_ns
        self.seen.add(signature['frame_id']);self.sequence=signature['sequence'];self.time_ns=signature['time_ns']
        return gap<=self.max_gap_ns
