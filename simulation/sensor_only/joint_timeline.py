"""Versioned independent q6 stream and exposure-time image alignment.

This module has no simulator, object state, contact, or fault-plan access.
Times must already share one declared clock domain; it does not synchronize
hardware clocks. Exposure alignment uses the latest measured sample at or
before exposure, with at most 2ms skew, without extrapolation/interpolation.
"""
from collections import deque
from dataclasses import dataclass
import json
from uuid import UUID
import numpy as np
from simulation.sensor_only.contract import SCHEMA,decode,frozen_array

JOINT_SCHEMA='measured_q6_timeline_v1'
IMAGE_SCHEMA='wrist_rgbd_independent_q6_v1'
JOINT_FIELDS={'schema','session_id','sample_id','sequence','clock_domain','time_ns',
              'received_time_ns','calibration_sha256','available'}
IMAGE_FIELDS={'schema','session_id','frame_id','sequence','clock_domain','rgb_time_ns',
              'depth_time_ns','received_time_ns','calibration_sha256'}

class TimelineError(ValueError):pass

def _uint(x):return type(x)is int and x>=0
def _uuid(x):
    try:return type(x)is str and str(UUID(x))==x
    except (ValueError,TypeError,AttributeError):return False
def _digest(x):return type(x)is str and len(x)==64 and all(c in '0123456789abcdef' for c in x)

@dataclass(frozen=True)
class JointSample:
    metadata_json:str
    q_deg:tuple|None
    @property
    def meta(self):return json.loads(self.metadata_json)
    def wire(self):return dict(self.meta,q_deg=None if self.q_deg is None else list(self.q_deg))

def decode_joint(meta,q_deg):
    if type(meta)is not dict or set(meta)!=JOINT_FIELDS or meta.get('schema')!=JOINT_SCHEMA:raise TimelineError('JOINT_WIRE')
    if not all(_uuid(meta[k]) for k in ['session_id','sample_id','clock_domain']) or not _digest(meta['calibration_sha256']):raise TimelineError('JOINT_IDENTITY')
    if not all(_uint(meta[k]) for k in ['sequence','time_ns','received_time_ns']):raise TimelineError('JOINT_CLOCK')
    if meta['time_ns']>meta['received_time_ns']:raise TimelineError('JOINT_NEGATIVE_LATENCY')
    if type(meta['available'])is not bool:raise TimelineError('JOINT_AVAILABILITY')
    if not meta['available']:
        if q_deg is not None:raise TimelineError('UNAVAILABLE_Q_PAYLOAD')
        q=None
    else:
        a=np.asarray(q_deg)
        if a.shape!=(6,) or a.dtype.kind not in 'fi' or not np.isfinite(a).all():raise TimelineError('JOINT_Q6')
        q=tuple(float(x) for x in a)
    return JointSample(json.dumps(meta,sort_keys=True),q)

def joint_from_wire(wire):
    if type(wire)is not dict or set(wire)!=JOINT_FIELDS|{'q_deg'}:raise TimelineError('JOINT_WIRE')
    return decode_joint({k:wire[k] for k in JOINT_FIELDS},wire['q_deg'])

@dataclass(frozen=True)
class ImageFrame:
    metadata_json:str
    rgb:np.ndarray
    depth_m:np.ndarray
    @property
    def meta(self):return json.loads(self.metadata_json)

def decode_frame(meta,rgb,depth_m,calibration,digest):
    if type(meta)is not dict or set(meta)!=IMAGE_FIELDS or meta.get('schema')!=IMAGE_SCHEMA:raise TimelineError('IMAGE_WIRE')
    if not all(_uuid(meta[k]) for k in ['session_id','frame_id','clock_domain']):raise TimelineError('IMAGE_IDENTITY')
    if not _digest(digest) or meta['calibration_sha256']!=digest:raise TimelineError('IMAGE_CALIBRATION')
    if not all(_uint(meta[k]) for k in ['sequence','rgb_time_ns','depth_time_ns','received_time_ns']):raise TimelineError('IMAGE_CLOCK')
    tr,td,received=[meta[k] for k in ['rgb_time_ns','depth_time_ns','received_time_ns']]
    if td>tr or tr>received:raise TimelineError('IMAGE_NEGATIVE_LATENCY')
    if tr-td>5_000_000 or received-tr>200_000_000:raise TimelineError('IMAGE_SYNCHRONIZATION')
    rgb=np.asarray(rgb);depth_m=np.asarray(depth_m);h,w=calibration['height'],calibration['width']
    if rgb.dtype!=np.uint8 or rgb.shape!=(h,w,3):raise TimelineError('IMAGE_RGB')
    if depth_m.dtype!=np.float32 or depth_m.shape!=(h,w) or np.isinf(depth_m).any():raise TimelineError('IMAGE_DEPTH')
    valid=np.isfinite(depth_m);lo,hi=calibration['depth_working_range_m']
    if np.any((depth_m[valid]<lo)|(depth_m[valid]>hi)):raise TimelineError('IMAGE_DEPTH_RANGE')
    return ImageFrame(json.dumps(meta,sort_keys=True),frozen_array(rgb,np.uint8),frozen_array(depth_m,np.float32))

def save_frame(path,frame):
    np.savez_compressed(path,metadata_json=np.array(frame.metadata_json),rgb=frame.rgb,depth_m=frame.depth_m)

def load_frame(path,calibration,digest):
    with np.load(path,allow_pickle=False) as z:
        if set(z.files)!={'metadata_json','rgb','depth_m'}:raise TimelineError('IMAGE_WIRE')
        return decode_frame(json.loads(str(z['metadata_json'].item())),z['rgb'],z['depth_m'],calibration,digest)

class JointTimeline:
    def __init__(self,session_id,clock_domain,calibration_sha256,*,history_limit=512):
        if not _uuid(session_id) or not _uuid(clock_domain) or not _digest(calibration_sha256):raise TimelineError('STREAM_IDENTITY')
        if type(history_limit)is not int or history_limit<2:raise TimelineError('HISTORY_LIMIT')
        self.session_id=session_id;self.clock_domain=clock_domain;self.digest=calibration_sha256
        self.samples=deque(maxlen=history_limit);self.seen=set();self.now_ns=None
        self.max_exposure_skew_ns=2_000_000;self.max_current_age_ns=30_000_000

    def _check_now(self,now_ns):
        if not _uint(now_ns) or (self.now_ns is not None and now_ns<self.now_ns):raise TimelineError('CLOCK_ROLLBACK')

    def accept(self,sample,now_ns):
        self._check_now(now_ns);sample=decode_joint(sample.meta,sample.q_deg);m=sample.meta
        if m['session_id']!=self.session_id:raise TimelineError('JOINT_SESSION_CHANGED')
        if m['clock_domain']!=self.clock_domain:raise TimelineError('CLOCK_DOMAIN_MISMATCH')
        if m['calibration_sha256']!=self.digest:raise TimelineError('JOINT_CALIBRATION')
        if m['received_time_ns']>now_ns:raise TimelineError('JOINT_NOT_RECEIVED')
        if m['sample_id'] in self.seen:raise TimelineError('DUPLICATE_JOINT_ID')
        previous=self.samples[-1].meta if self.samples else None
        if previous and (m['sequence']<=previous['sequence'] or m['time_ns']<=previous['time_ns']):raise TimelineError('REORDERED_JOINT')
        continuous=bool(previous and m['sequence']==previous['sequence']+1 and m['time_ns']-previous['time_ns']<=2_000_000 and m['available'] and previous['available'])
        self.samples.append(sample);self.seen.add(m['sample_id']);self.now_ns=now_ns
        return continuous

    def exposure(self,time_ns,now_ns):
        self._check_now(now_ns)
        if not _uint(time_ns) or time_ns>now_ns:raise TimelineError('FUTURE_EXPOSURE')
        self.now_ns=now_ns
        candidates=[s for s in self.samples if s.meta['time_ns']<=time_ns and s.meta['received_time_ns']<=now_ns]
        if not candidates:raise TimelineError('EXPOSURE_HISTORY_MISSING')
        s=candidates[-1];m=s.meta
        if not m['available']:raise TimelineError('EXPOSURE_JOINT_UNAVAILABLE')
        if time_ns-m['time_ns']>self.max_exposure_skew_ns:raise TimelineError('EXPOSURE_SKEW')
        return s

    def current(self,now_ns):
        self._check_now(now_ns);self.now_ns=now_ns
        if not self.samples:raise TimelineError('CURRENT_JOINT_MISSING')
        s=self.samples[-1];m=s.meta
        if not m['available']:raise TimelineError('CURRENT_JOINT_UNAVAILABLE')
        if now_ns-m['time_ns']>self.max_current_age_ns:raise TimelineError('STALE_CURRENT_Q6')
        return s

def exposure_packet(frame,timeline,calibration,digest,now_ns):
    """Adapt to the frozen perception API using exposure q, never latest q."""
    m=frame.meta
    if set(m)!=IMAGE_FIELDS or m.get('schema')!=IMAGE_SCHEMA:raise TimelineError('IMAGE_WIRE')
    if m['session_id']!=timeline.session_id:raise TimelineError('IMAGE_SESSION_CHANGED')
    if m['clock_domain']!=timeline.clock_domain:raise TimelineError('CLOCK_DOMAIN_MISMATCH')
    if m['calibration_sha256']!=timeline.digest or digest!=timeline.digest:raise TimelineError('IMAGE_CALIBRATION')
    if m['received_time_ns']>now_ns:raise TimelineError('IMAGE_NOT_RECEIVED')
    sample=timeline.exposure(m['rgb_time_ns'],now_ns)
    legacy={k:v for k,v in m.items() if k!='clock_domain'}
    legacy.update(schema=SCHEMA,joint_time_ns=sample.meta['time_ns'])
    packet=decode(legacy,frame.rgb,frame.depth_m,np.array(sample.q_deg,dtype=float),calibration,digest)
    return packet,sample
