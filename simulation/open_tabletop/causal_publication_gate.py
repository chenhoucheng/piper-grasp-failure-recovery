"""Sensor-metadata-only completion admission; no simulator or scenario access."""
from uuid import UUID
from types import MappingProxyType
from simulation.sensor_only.contract import META_FIELDS,SCHEMA


class CompletionRejected(ValueError):
    pass


class CompletionGate:
    def __init__(self,calibration_sha256,max_rgb_age_ns=300_000_000,max_joint_age_ns=30_000_000):
        self.calibration_sha256=calibration_sha256;self.max_rgb_age_ns=max_rgb_age_ns;self.max_joint_age_ns=max_joint_age_ns
        self.session=None;self.latest=None;self.seen=set();self.pending={};self.closed=set()

    def begin(self,meta,start_ns,service_ticks):
        if set(meta)!=META_FIELDS or meta['schema']!=SCHEMA or meta['calibration_sha256']!=self.calibration_sha256:raise CompletionRejected('WIRE_METADATA')
        for k in ['session_id','frame_id']:
            try:assert str(UUID(meta[k]))==meta[k]
            except (ValueError,TypeError,AssertionError):raise CompletionRejected('IDENTITY') from None
        if type(start_ns)is not int or type(service_ticks)is not int or start_ns<0 or service_ticks<0:raise CompletionRejected('SERVICE_CLOCK')
        for k in ['sequence','rgb_time_ns','depth_time_ns','joint_time_ns','received_time_ns']:
            if type(meta[k])is not int or meta[k]<0:raise CompletionRejected('SOURCE_CLOCK')
        if meta['rgb_time_ns']>start_ns or meta['joint_time_ns']>meta['rgb_time_ns']:raise CompletionRejected('FUTURE_SOURCE')
        if self.session is not None and meta['session_id']!=self.session:raise CompletionRejected('SESSION_CHANGED')
        if meta['frame_id'] in self.seen:raise CompletionRejected('DUPLICATE_SOURCE')
        if self.latest is not None and(meta['sequence']<=self.latest['sequence'] or meta['rgb_time_ns']<=self.latest['source_ns']):raise CompletionRejected('REORDERED_SOURCE')
        token=MappingProxyType(dict(frame_id=meta['frame_id'],session_id=meta['session_id'],sequence=meta['sequence'],source_ns=meta['rgb_time_ns'],joint_ns=meta['joint_time_ns'],
            start_ns=start_ns,service_end_ns=start_ns+service_ticks*2_000_000))
        self.session=meta['session_id'];self.latest=token;self.seen.add(token['frame_id']);self.pending[token['frame_id']]=token
        return token

    def complete(self,token,now_ns,latest_meta):
        fid=token['frame_id']
        if fid in self.closed:return False,'DUPLICATE_COMPLETION'
        if self.pending.get(fid)is not token:return False,'UNREGISTERED_COMPLETION'
        if type(now_ns)is not int or now_ns<token['service_end_ns']:return False,'SERVICE_NOT_FINISHED'
        reason=None
        if(set(latest_meta)!=META_FIELDS or token is not self.latest or latest_meta['frame_id']!=fid or latest_meta['session_id']!=token['session_id'] or latest_meta['sequence']!=token['sequence']
           or latest_meta['rgb_time_ns']!=token['source_ns'] or latest_meta['joint_time_ns']!=token['joint_ns']):reason='SUPERSEDED_SOURCE'
        elif now_ns-token['source_ns']>self.max_rgb_age_ns:reason='STALE_RGB'
        elif now_ns-token['joint_ns']>self.max_joint_age_ns:reason='STALE_Q6'
        self.pending.pop(fid);self.closed.add(fid)
        return reason is None,'ACCEPTED' if reason is None else reason
