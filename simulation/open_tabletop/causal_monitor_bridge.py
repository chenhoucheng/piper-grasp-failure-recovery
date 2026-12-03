"""Complete fixed monitor service before publishing the original packet-q hold."""
import time
import numpy as np
from simulation.open_tabletop.causal_publication_gate import CompletionGate,CompletionRejected


class CausalPublicationUnknown(RuntimeError):
    pass


class CausalMonitorMixin:
    def __init__(self,spec):
        super().__init__(spec);self.completion_gate=CompletionGate(self.calhash);self.publications=[]

    def _reject_completion(self,reason,packet,row):
        feedback=self.joint_feedback();self.reference=np.array(feedback['q_deg'],dtype=float)
        row.update(status='REJECTED',reason=reason,rejection_hold_ns=feedback['time_ns'],measured_joint_sample_id=feedback['sample_id'])
        self.actions.append(dict(kind='CAUSAL_REJECTED_RESULT_Q_HOLD',time_s=self.steps*.002,phase=self.phase,reason=reason,
            source_frame_id=packet.meta['frame_id'],source_ns=packet.meta['rgb_time_ns'],joint_time_ns=feedback['time_ns'],
            measured_joint_sample_id=feedback['sample_id'],reference_deg=self.reference.tolist(),gripper_command_unchanged=True))
        raise CausalPublicationUnknown(reason)

    def tick(self,callback):
        assert self.spec['receiver']=='periodic' and self.monitor_ticks==2
        self._check_age();stopped=False
        if self._last_source_step is None or self.steps-self._last_source_step>=50:
            packet=self._source(self.phase,'monitor' if callback else 'background')
            if packet is not None and callback:
                row=dict(frame_id=packet.meta['frame_id'],sequence=packet.meta['sequence'],source_ns=packet.meta['rgb_time_ns'],
                    joint_source_ns=packet.meta['joint_time_ns'],service_start_ns=self.steps*2_000_000,phase=self.phase,
                    reference_before_service_deg=self.reference.tolist(),gripper_command_before=self.command)
                self.publications.append(row)
                try:token=self.completion_gate.begin(packet.meta,self.steps*2_000_000,self.monitor_ticks)
                except CompletionRejected as exc:self._reject_completion(str(exc),packet,row)
                begin=time.perf_counter_ns();stop=callback(packet);wall=time.perf_counter_ns()-begin
                self.computations.append(dict(start_step=self.steps,wall_ns=wall,phase=self.phase,scheduled_ticks=self.monitor_ticks,kind='rgb_monitor'))
                # Keep the pre-callback reference through both physics steps.
                for _ in range(self.monitor_ticks):self.step()
                row.update(service_end_ns=self.steps*2_000_000,reference_after_service_before_publication_deg=self.reference.tolist(),stop_requested=bool(stop),
                    nominal_service_end_ns=token['service_end_ns'],callback_wall_ns=wall,gripper_command_after_service=self.command)
                try:self._check_age()
                except BaseException:
                    row.update(status='CAMERA_GAP_BEFORE_PUBLICATION',result_accepted=False);raise
                accepted,reason=self.completion_gate.complete(token,self.steps*2_000_000,self._last_packet.meta)
                row.update(result_accepted=accepted,admission_reason=reason,result_completed_ns=self.steps*2_000_000)
                if not accepted:self._reject_completion(reason,packet,row)
                row.update(status='ACCEPTED',reference_published_ns=None)
                if stop and self.phase in ['transport','held_check']:
                    # Isolate publication order: retain the same original packet q6.
                    # It is26ms old at nominal completion, within the30ms guard.
                    self.reference=packet.q_deg.copy();row['reference_published_ns']=self.steps*2_000_000
                    row['published_reference_deg']=self.reference.tolist()
                    self.actions.append(dict(kind='SENSOR_Q_HOLD_REFERENCE',time_s=self.steps*.002,phase=self.phase,
                        source_frame_id=packet.meta['frame_id'],source_ns=packet.meta['joint_time_ns'],reference_deg=self.reference.tolist(),
                        gripper_command_unchanged=True,service_end_ns=row['service_end_ns'],reference_source='unchanged trigger packet q6, age checked at publication'))
                if stop:
                    self.actions.append(dict(kind='FREEZE_REFERENCE',time_s=self.steps*.002,phase=self.phase,
                        source_frame_id=packet.meta['frame_id'],source_ns=packet.meta['rgb_time_ns'],reference_deg=self.reference.tolist()))
                    self.monitor_stop=True;stopped=True
        # Retain the outer BurstRecoveryBridge post-tick freshness check.
        self._check_age();return stopped
