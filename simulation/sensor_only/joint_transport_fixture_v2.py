"""Versioned private variable-latency FIFO telemetry; no schedule enters policy."""
from uuid import uuid4
from simulation.sensor_only.joint_transport_fixture import JointTransportFixture
from simulation.sensor_only.joint_timeline import JOINT_SCHEMA,decode_joint

class VariableJointTransport(JointTransportFixture):
    def __init__(self,timeline,config):
        super().__init__(timeline,config);self.previous_receive_ns=-1
    def capture(self,q_deg,time_ns,sequence):
        c=self.config;latency=c['latency_ns']
        for start,value in c.get('latency_schedule_ns',[]):
            if time_ns>=start:latency=value
        requested=time_ns+latency
        # Explicit FIFO channel: decreasing delay may bunch ordered arrivals.
        receive=max(requested,self.previous_receive_ns)
        self.previous_receive_ns=receive
        sample=decode_joint(dict(schema=JOINT_SCHEMA,session_id=self.timeline.session_id,sample_id=str(uuid4()),sequence=sequence,
            clock_domain=self.timeline.clock_domain,time_ns=time_ns,received_time_ns=receive,calibration_sha256=self.timeline.digest,available=True),q_deg)
        dropped=any(lo<=time_ns<hi for lo,hi in c.get('drop_source_windows_ns',[]))
        self.captures.append(dict(capture_time_ns=time_ns,wire=sample.wire(),channel_dropped=dropped,source_clock_corrupted=False,
            requested_latency_ns=latency,fifo_extra_delay_ns=receive-requested))
        if not dropped:self._enqueue(sample,receive,False)
        return sample
