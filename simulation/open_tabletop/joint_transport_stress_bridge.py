"""Sensor-only supervisory delay backend on the frozen dual-time controller.

The simulated motor PI retains its original immediate local q feedback. Only
the supervisory telemetry channel is delayed; no end-to-end CAN servo claim.
RGB-D is staged at exposure, then paired after declared22ms camera delivery.
"""
from pathlib import Path
import hashlib,json,time
import numpy as np
from simulation.sensor_only.joint_timeline import IMAGE_SCHEMA,decode_frame,exposure_packet,save_frame,TimelineError
from simulation.sensor_only.joint_transport_fixture import JointTransportFixture
from simulation.open_tabletop.dual_time_controller_bridge import DualTimeControllerBridge
from simulation.open_tabletop.control_step_watchdog_bridge import ControlStepWatchdogBridge
from simulation.open_tabletop.packet_archive_codec import write_packet_lzma

class JointTransportStressBridge(DualTimeControllerBridge):
    def __init__(self,spec):
        self.fixture=spec['transport_fixture'];self.transport=None;self.control_journal=[];self.acquisition_q6=[];self.frame_transport=[]
        self.clock_queries=0
        super().__init__(spec)
        (self.output/'image_only').mkdir()

    def _wall_clock(self):
        # Fixed40ms per visual call: controlled component service, not wall time.
        value=self.clock_queries*self.fixture['service_ns'];self.clock_queries+=1;return value

    def _record_independent_joint(self):
        if self.transport is None:self.transport=JointTransportFixture(self.joint_timeline,self.fixture)
        now=self.steps*2_000_000;q=np.degrees(self.data.qpos[:6]).copy()
        self.acquisition_q6.append([now,*q.tolist()])
        sample=self.transport.capture(q,now,self.steps)
        self._joint_stream.write(json.dumps(sample.wire(),separators=(',',':'))+'\n');self.independent_joint_count+=1
        self.transport.dispatch(now)

    def step(self):
        start=self.steps;native=self._native_count;reference=self.reference.tolist();grip=self.command;error=None
        try:return super().step()
        except BaseException as exc:error=type(exc).__name__+': '+str(exc);raise
        finally:
            if self.steps==start+1:
                before=self._watchdog_control_before;assert before['start_ns']==start*2_000_000
                self.control_journal.append(dict(start_ns=start*2_000_000,end_ns=self.steps*2_000_000,first_native_row_index=native,
                    native_steps=self._native_count-native,reference_deg=before['reference_deg'],reference_before_call_deg=reference,gripper_command=before['gripper_command'],
                    actuated_q6_rad=self.data.ctrl[:6].tolist(),actuated_gripper=float(self.data.ctrl[6]),
                    physics_control_integrated=True,method_returned_without_error=error is None,error_after_integration=error))

    def persist_packet(self,path,packet):
        m=packet.meta;meta={k:v for k,v in m.items() if k!='joint_time_ns'}
        meta.update(schema=IMAGE_SCHEMA,clock_domain=self.joint_clock,received_time_ns=m['rgb_time_ns']+22_000_000)
        rgb=packet.rgb;depth=packet.depth_m;impaired=m['rgb_time_ns']>=self.fixture.get('invalid_image_start_ns',10**30)
        if impaired:rgb=np.full_like(rgb,80);depth=np.full_like(depth,np.nan)
        self._staged_frame=decode_frame(meta,rgb,depth,self.cal,self.calhash);self._staged_path=Path(path)
        self._staged_image_impaired=impaired
        # Archive the strict image-only wire, without an instantaneous-q shortcut.
        save_frame(self.output/'image_only'/f"{m['sequence']:05d}.npz",self._staged_frame)

    def _source(self,phase,consumer):
        before=self.seq;previous_packet=self._last_packet;previous_frame=self._last_frame;previous_source=self._last_delivery_ns
        returned=None;pending_error=None
        try:returned=ControlStepWatchdogBridge._source(self,phase,consumer)
        except BaseException as exc:pending_error=exc
        if self.seq>before:
            frame=self._staged_frame;m=frame.meta;delivery=self.delivery[-1]
            row=dict(sequence=m['sequence'],frame_id=m['frame_id'],source_ns=m['rgb_time_ns'],ready_ns=self.steps*2_000_000,
                channel_delivered=delivery['channel_delivered'],impaired=self._staged_image_impaired,
                rgb_sha256=hashlib.sha256(frame.rgb.tobytes()).hexdigest(),depth_sha256=hashlib.sha256(frame.depth_m.tobytes()).hexdigest())
            try:
                packet,pose=exposure_packet(frame,self.joint_timeline,self.cal,self.calhash,self.steps*2_000_000)
                begin=time.perf_counter_ns();check=write_packet_lzma(self._staged_path,packet)
                self.archive_checks.append(dict(sequence=m['sequence'],wall_ns=time.perf_counter_ns()-begin,**check))
                (self.output/'frames'/f"{m['sequence']:05d}.json").write_text(frame.metadata_json,encoding='utf8')
                row.update(alignment='PAIRED',exposure_joint_sample_id=pose.meta['sample_id'],exposure_joint_time_ns=pose.meta['time_ns'],exposure_q_deg=list(pose.q_deg))
                self.image_alignments.append(row.copy())
                if delivery['channel_delivered']:self._last_packet=packet;self._last_frame=frame
            except TimelineError as exc:
                row.update(alignment='UNPAIRED',alignment_error=str(exc));self._last_packet=previous_packet;self._last_frame=previous_frame;self._last_delivery_ns=previous_source
                if delivery['channel_delivered']:pending_error=exc
            self.frame_transport.append(row)
        if pending_error is not None:raise pending_error
        return None if returned is None else self._last_packet
