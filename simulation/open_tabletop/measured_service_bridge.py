"""Measured function minimum elapsed service, original camera/monitor waits."""
import time
import numpy as np
from simulation.open_tabletop.measured_service_gate import MeasuredCompletionGate,ceil_ticks
from simulation.open_tabletop.causal_publication_gate import CompletionRejected


class MeasuredServiceMixin:
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.completion_gate=MeasuredCompletionGate(self.calhash);self.compute_services=[]
    def _wall_clock(self):return time.perf_counter_ns()
    def compute(self,function,monitor=None):
        start=self.steps;phase=self.phase;begin=self._wall_clock();result=function();wall=self._wall_clock()-begin;ticks=ceil_ticks(wall)
        self.computations.append(dict(start_step=start,wall_ns=wall,phase=phase,scheduled_ticks=ticks,kind='compute'))
        row=dict(start_ns=start*2_000_000,phase=phase,wall_ns=wall,charged_ticks=ticks,nominal_end_ns=(start+ticks)*2_000_000,status='RUNNING');self.compute_services.append(row)
        target=start+ticks;active=monitor;interrupted=False;self.monitor_stop=False
        try:
            while self.steps<target:
                if self.tick(active):interrupted=True;active=None
                if self.steps<target:self.step()
        except BaseException as exc:
            row.update(status='ABORTED',end_ns=self.steps*2_000_000,exception=type(exc).__name__);raise
        row.update(status='COMPLETED',end_ns=self.steps*2_000_000,monitor_interrupted=interrupted,
            extra_elapsed_ticks=self.steps-start-ticks)
        return result

    def tick(self,callback):
        assert self.spec['receiver']=='periodic';self._check_age();stopped=False
        if self._last_source_step is None or self.steps-self._last_source_step>=50:
            packet=self._source(self.phase,'monitor' if callback else 'background')
            if packet is not None and callback:
                row=dict(frame_id=packet.meta['frame_id'],sequence=packet.meta['sequence'],source_ns=packet.meta['rgb_time_ns'],joint_source_ns=packet.meta['joint_time_ns'],
                    service_start_ns=self.steps*2_000_000,phase=self.phase,reference_before_service_deg=self.reference.tolist(),gripper_command_before=self.command)
                self.publications.append(row)
                try:request=self.completion_gate.reserve(packet.meta,self.steps*2_000_000)
                except CompletionRejected as exc:self._reject_completion(str(exc),packet,row)
                begin=self._wall_clock();stop=callback(packet);wall=self._wall_clock()-begin;token=self.completion_gate.bind(request,wall);ticks=token['charged_ticks']
                row.update(charged_ticks=ticks,nominal_service_end_ns=token['service_end_ns'],callback_wall_ns=wall,stop_requested=bool(stop))
                self.computations.append(dict(start_step=self.steps,wall_ns=wall,phase=self.phase,scheduled_ticks=ticks,kind='rgb_monitor'))
                try:
                    for _ in range(ticks):self._check_age();self.step()
                    self._check_age()
                except BaseException:
                    self.completion_gate.cancel(token);row.update(status='CAMERA_GAP_DURING_SERVICE',result_accepted=False,service_abort_ns=self.steps*2_000_000);raise
                row.update(service_end_ns=self.steps*2_000_000,reference_after_service_before_publication_deg=self.reference.tolist(),gripper_command_after_service=self.command)
                accepted,reason=self.completion_gate.complete(token,self.steps*2_000_000,self._last_packet.meta)
                row.update(result_accepted=accepted,admission_reason=reason,result_completed_ns=self.steps*2_000_000)
                if not accepted:self._reject_completion(reason,packet,row)
                row.update(status='ACCEPTED',reference_published_ns=None)
                if stop and self.phase in ['transport','held_check']:
                    self.reference=packet.q_deg.copy();row.update(reference_published_ns=self.steps*2_000_000,published_reference_deg=self.reference.tolist())
                    self.actions.append(dict(kind='SENSOR_Q_HOLD_REFERENCE',time_s=self.steps*.002,phase=self.phase,source_frame_id=packet.meta['frame_id'],source_ns=packet.meta['joint_time_ns'],
                        reference_deg=self.reference.tolist(),gripper_command_unchanged=True,service_end_ns=row['service_end_ns'],reference_source='trigger packet q6, age checked after measured service'))
                if stop:
                    self.actions.append(dict(kind='FREEZE_REFERENCE',time_s=self.steps*.002,phase=self.phase,source_frame_id=packet.meta['frame_id'],source_ns=packet.meta['rgb_time_ns'],reference_deg=self.reference.tolist()))
                    self.monitor_stop=True;stopped=True
        self._check_age();return stopped
