"""Controlled supervisory q6 telemetry fixtures, independent of physics.

Capture/arrival schedules are private test-backend inputs, not policy fields.
The policy receives only decoded measured-q samples at their actual arrival.
"""
import heapq
from uuid import uuid4
from simulation.sensor_only.joint_timeline import JOINT_SCHEMA,decode_joint,TimelineError

class JointTransportFixture:
    def __init__(self,timeline,config):
        self.timeline=timeline;self.config=dict(config);self.queue=[];self.serial=0
        self.captures=[];self.deliveries=[];self.paused=False

    def capture(self,q_deg,time_ns,sequence):
        c=self.config;latency=c['latency_ns'];extra=c.get('reorder_extra_ns',0) if time_ns==c.get('reorder_source_ns') else 0
        wire_time=time_ns-c.get('rollback_ns',0) if time_ns==c.get('rollback_source_ns') else time_ns
        receive=time_ns+latency+extra
        sample=decode_joint(dict(schema=JOINT_SCHEMA,session_id=self.timeline.session_id,sample_id=str(uuid4()),sequence=sequence,
            clock_domain=self.timeline.clock_domain,time_ns=wire_time,received_time_ns=receive,calibration_sha256=self.timeline.digest,available=True),q_deg)
        dropped=any(lo<=time_ns<hi for lo,hi in c.get('drop_source_windows_ns',[]))
        self.captures.append(dict(capture_time_ns=time_ns,wire=sample.wire(),channel_dropped=dropped,source_clock_corrupted=wire_time!=time_ns))
        if not dropped:self._enqueue(sample,receive,False)
        if not dropped and time_ns==c.get('duplicate_source_ns'):self._enqueue(sample,receive+2_000_000,True)
        return sample

    def _enqueue(self,sample,arrival,duplicate):
        heapq.heappush(self.queue,(arrival,self.serial,sample,duplicate));self.serial+=1

    def dispatch(self,now_ns):
        while self.queue and self.queue[0][0]<=now_ns:
            arrival,_,sample,duplicate=heapq.heappop(self.queue)
            row=dict(sample_id=sample.meta['sample_id'],sequence=sample.meta['sequence'],source_ns=sample.meta['time_ns'],
                declared_receive_ns=sample.meta['received_time_ns'],actual_arrival_ns=arrival,consumer_now_ns=now_ns,duplicate_delivery=duplicate)
            if self.paused:
                row.update(status='QUARANTINED_AFTER_TERMINATION');self.deliveries.append(row);continue
            try:
                continuous=self.timeline.accept(sample,now_ns);row.update(status='ACCEPTED',continuous=continuous)
            except TimelineError as exc:
                row.update(status='REJECTED',reason=str(exc));self.deliveries.append(row);raise
            self.deliveries.append(row)
