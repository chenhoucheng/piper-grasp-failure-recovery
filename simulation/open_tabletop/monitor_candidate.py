"""Isolate the two frozen visual monitor methods until completion admission."""
from copy import deepcopy
import hashlib,json
import numpy as np
from simulation.open_tabletop.actor import Actor
from simulation.open_tabletop.transport_scene_actor import TransportActor

INPUTS=('cal','rois','held','baseline','slip_count','hand_reference','transport_bad','transport_pause')
MUTABLE=('held','slip_count','transport_bad','transport_pause')
READONLY=tuple(k for k in INPUTS if k not in MUTABLE)

class CandidateError(RuntimeError):pass

def _json(v):
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return v.item()
    raise TypeError(type(v).__name__)

def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),default=_json,allow_nan=False).encode()).hexdigest()
def state(owner):return dict(fields={k:getattr(owner,k) for k in INPUTS},event_count=len(owner.events))

class MonitorCandidate:
    def __init__(self,callback,packet):
        self.owner=getattr(callback,'__self__',None);self.method=getattr(callback,'__func__',None)
        if type(self.owner)is not TransportActor or self.method not in (TransportActor.transport_monitor,Actor.monitor):raise CandidateError('UNSUPPORTED_MONITOR')
        self.packet=packet;self.base=digest(state(self.owner));self.status='PENDING';self.events=[]
        clone=object.__new__(TransportActor)
        for k in INPUTS:setattr(clone,k,deepcopy(getattr(self.owner,k)))
        clone.events=[]
        # The clone uses the class log method, never the real actor's attached
        # decision-clock closure. No real state or event is touched by evaluation.
        before=digest({k:getattr(clone,k) for k in READONLY})
        answer=self.method(clone,packet)
        if type(answer)is not bool:raise CandidateError('NON_BOOLEAN_MONITOR')
        if digest({k:getattr(clone,k) for k in READONLY})!=before:raise CandidateError('READONLY_MONITOR_STATE_CHANGED')
        self.stop=answer;self.after={k:deepcopy(getattr(clone,k)) for k in MUTABLE};self.events=deepcopy(clone.events)
        if any(e.get('frame_id')!=packet.meta['frame_id'] or e.get('time_ns')!=packet.meta['rgb_time_ns'] for e in self.events):raise CandidateError('CANDIDATE_EVENT_SOURCE_CHANGED')
        self.receipt=dict(method=self.method.__name__,base_state_sha256=self.base,candidate_state_sha256=digest(self.after),
            candidate_events=[e['event'] for e in self.events],stop_requested=answer,state_status='PENDING')
    def discard(self,reason):
        if self.status!='PENDING':raise CandidateError('CANDIDATE_ALREADY_CLOSED')
        self.status='DISCARDED';self.receipt.update(state_status=self.status,discard_reason=reason,
            original_state_unchanged=digest(state(self.owner))==self.base)
    def commit(self,now_ns):
        if self.status!='PENDING':raise CandidateError('CANDIDATE_ALREADY_CLOSED')
        if digest(state(self.owner))!=self.base:raise CandidateError('ACTOR_STATE_CONFLICT')
        if any(e.get('frame_id')!=self.packet.meta['frame_id'] or e.get('time_ns')!=self.packet.meta['rgb_time_ns'] for e in self.events):raise CandidateError('CANDIDATE_EVENT_SOURCE_CHANGED')
        for k,v in self.after.items():setattr(self.owner,k,deepcopy(v))
        for e in self.events:
            self.owner.log(e['event'],self.packet,**{k:v for k,v in e.items() if k not in ('event','frame_id','time_ns')})
        self.status='COMMITTED';self.receipt.update(state_status=self.status,state_commit_ns=now_ns,
            committed_state_sha256=digest(state(self.owner)))

def request_fresh_reobservation(owner,packet,now_ns,reason):
    """Availability uncertainty: enter the existing visual pause/replan route."""
    if owner.transport_pause is None:
        owner.transport_pause=dict(frame_id=packet.meta['frame_id'],time_ns=packet.meta['rgb_time_ns'],
            sequence=packet.meta['sequence'],session_id=packet.meta['session_id'],reason=reason)
        owner.log('STALE_MONITOR_FRESH_FRAME_PAUSE',packet,decision_time_ns=now_ns,reason=reason,
            failure_confirmed=False,old_path_must_be_replanned=True)
