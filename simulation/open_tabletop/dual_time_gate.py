"""Independent version: exposure-pose proof plus current-q completion proof.

No actuator adoption is performed here. A future controller integration must
apply the admitted current q for holds/replans and retain transactional commit,
camera watchdog and existing UNKNOWN budgets. This is not a hardware clock map.
"""
from dataclasses import dataclass
from types import MappingProxyType
import json
from simulation.sensor_only.joint_timeline import TimelineError,decode_frame,exposure_packet
from simulation.open_tabletop.measured_service_gate import ceil_ticks

@dataclass(frozen=True,eq=False)
class DualTimeToken:
    image_metadata_json:str
    exposure_sample:object
    start_ns:int
    service_end_ns:int
    charged_ticks:int|None=None
    wall_ns:int|None=None

class DualTimeCompletionGate:
    def __init__(self,calibration,digest):
        self.calibration=calibration;self.digest=digest;self.pending={};self.closed=set();self.seen=set()
        self.latest=None;self.latest_image_meta=None;self.now_ns=None;self.session=None;self.clock_domain=None
        self.max_rgb_age_ns=300_000_000

    def _clock(self,now):
        if type(now)is not int or now<0 or (self.now_ns is not None and now<self.now_ns):raise TimelineError('GATE_CLOCK_ROLLBACK')

    def reserve(self,frame,now_ns,timeline):
        self._clock(now_ns)
        frame=decode_frame(frame.meta,frame.rgb,frame.depth_m,self.calibration,self.digest);m=frame.meta
        if self.session is not None and m['session_id']!=self.session:raise TimelineError('IMAGE_SESSION_CHANGED')
        if self.clock_domain is not None and m['clock_domain']!=self.clock_domain:raise TimelineError('CLOCK_DOMAIN_MISMATCH')
        if m['frame_id'] in self.seen:raise TimelineError('DUPLICATE_IMAGE')
        if self.latest_image_meta and (m['sequence']<=self.latest_image_meta['sequence'] or m['rgb_time_ns']<=self.latest_image_meta['rgb_time_ns']):raise TimelineError('REORDERED_IMAGE')
        if m['rgb_time_ns']>now_ns or m['received_time_ns']>now_ns:raise TimelineError('IMAGE_NOT_RECEIVED')
        if now_ns-m['rgb_time_ns']>self.max_rgb_age_ns:raise TimelineError('STALE_RGB')
        packet,pose=exposure_packet(frame,timeline,self.calibration,self.digest,now_ns)
        token=DualTimeToken(frame.metadata_json,pose,now_ns,now_ns)
        self.pending[m['frame_id']]=token;self.seen.add(m['frame_id']);self.latest=token
        self.latest_image_meta=m;self.now_ns=now_ns;self.session=m['session_id'];self.clock_domain=m['clock_domain']
        return token,packet

    def bind(self,request,wall_ns):
        ticks=ceil_ticks(wall_ns);fid=self.latest_image_meta['frame_id'] if self.latest is request else None
        if fid is None or self.pending.get(fid)is not request or request.wall_ns is not None:raise TimelineError('REQUEST_ALREADY_BOUND_OR_CLOSED')
        token=DualTimeToken(request.image_metadata_json,request.exposure_sample,request.start_ns,request.start_ns+ticks*2_000_000,ticks,wall_ns)
        self.pending[fid]=token;self.latest=token;return token

    def complete(self,token,now_ns,latest_frame,timeline):
        self._clock(now_ns);fid=json.loads(token.image_metadata_json)['frame_id']
        if self.pending.get(fid)is not token:return False,'DUPLICATE_OR_UNREGISTERED_COMPLETION',None
        if token.wall_ns is None:return False,'UNBOUND_COMPLETION',None
        if now_ns<token.service_end_ns:return False,'SERVICE_NOT_FINISHED',None
        self.now_ns=now_ns;reason=None;current=None
        if self.latest is not token or latest_frame.metadata_json!=token.image_metadata_json:reason='SUPERSEDED_IMAGE'
        elif now_ns-self.latest_image_meta['rgb_time_ns']>self.max_rgb_age_ns:reason='STALE_RGB'
        elif timeline.session_id!=self.session or timeline.clock_domain!=self.clock_domain or timeline.digest!=self.digest:reason='JOINT_STREAM_IDENTITY'
        else:
            try:current=timeline.current(now_ns)
            except TimelineError as exc:reason=str(exc)
        self.pending.pop(fid);self.closed.add(fid)
        if reason:return False,reason,None
        proof=MappingProxyType(dict(image_source_ns=self.latest_image_meta['rgb_time_ns'],image_frame_id=fid,
            exposure_sample=token.exposure_sample,current_sample=current,completed_ns=now_ns))
        return True,'ACCEPTED',proof

    def cancel(self,token):
        fid=json.loads(token.image_metadata_json)['frame_id']
        if self.pending.get(fid)is not token:return False
        self.pending.pop(fid);self.closed.add(fid);return True
