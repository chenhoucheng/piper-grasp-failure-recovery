"""Versioned clock-budget recovery adapter; physical hardware is never used.

Only supervisory telemetry is delayed. Motor PI still reads immediate local q.
Camera and service costs here are controlled synthetic component conditions.
"""
import json
import numpy as np
from simulation.sensor_only.joint_transport_fixture_v2 import VariableJointTransport
from simulation.sensor_only.joint_timeline import TimelineError
from simulation.open_tabletop.joint_transport_stress_bridge import JointTransportStressBridge
from simulation.open_tabletop.measured_service_gate import ceil_ticks

class ControllerClockBridge(JointTransportStressBridge):
    def __init__(self,spec):
        self.recovery_deadline_ns=None;self.terminal_unknown=False;self.bounded_services=[];self.recovery_joint_guards=[]
        self.joint_guard_incidents=[];self.pending_joint_guard=None
        super().__init__(spec)
    def controller_time_ns(self):return self.steps*2_000_000
    def _record_independent_joint(self):
        if self.transport is None:self.transport=VariableJointTransport(self.joint_timeline,self.fixture)
        now=self.controller_time_ns();q=np.degrees(self.data.qpos[:6]).copy();self.acquisition_q6.append([now,*q.tolist()])
        sample=self.transport.capture(q,now,self.steps);self._joint_stream.write(json.dumps(sample.wire(),separators=(',',':'))+'\n');self.independent_joint_count+=1
        self.transport.dispatch(now)
    def _latch_camera_watchdog(self):
        if self.terminal_unknown:return
        count=len(self.watchdog_events);super()._latch_camera_watchdog()
        if len(self.watchdog_events)>count:
            self._pending_camera_gap.hold_controller_time_ns=self.watchdog_events[-1]['latch_ns']
            self.recovery_deadline_ns=self.watchdog_events[-1]['latch_ns']+5_000_000_000
    def _guard_current_joint(self):
        if self.pending_joint_guard is not None:return
        try:
            feedback=self.joint_feedback();self.recovery_joint_guards.append(dict(controller_ns=self.controller_time_ns(),sample_id=feedback['sample_id'],source_ns=feedback['time_ns']))
        except TimelineError as exc:
            row=dict(first_observed_ns=self.controller_time_ns(),notification_ns=None,reason=str(exc),inside_capture=bool(self._capture_depth),
                reference_deg=self.reference.tolist(),gripper_command=self.command)
            self.joint_guard_incidents.append(row)
            if self._capture_depth:self.pending_joint_guard=row
            else:row['notification_ns']=self.controller_time_ns();raise
    def _source(self,phase,consumer):
        result=None;error=None
        try:result=super()._source(phase,consumer)
        except BaseException as exc:error=exc
        if self.pending_joint_guard is not None:
            row=self.pending_joint_guard;row['notification_ns']=self.controller_time_ns();self.pending_joint_guard=None
            raise TimelineError(row['reason'])
        if error is not None:raise error
        return result
    def step(self):
        start=self.steps;error=None
        try:
            if self.recovery_deadline_ns is not None and not self.terminal_unknown:self._guard_current_joint()
            result=super().step()
            if self.recovery_deadline_ns is not None and not self.terminal_unknown:
                self._guard_current_joint()
            return result
        except BaseException as exc:error=type(exc).__name__+': '+str(exc);raise
        finally:
            if self.steps==start+1:
                row=self.control_journal[-1];row['inner_transport_step_returned_without_error']=row['method_returned_without_error']
                row['method_returned_without_error']=error is None
                if error:row['outer_recovery_guard_error_after_integration']=error
    def enter_terminal_unknown(self,reason):
        self.terminal_unknown=True;self.recovery_deadline_ns=None
        self.actions.append(dict(kind='TERMINAL_UNKNOWN_RETAIN_REFERENCE',time_s=self.steps*.002,phase=self.phase,reason=reason,
            reference_deg=self.reference.tolist(),gripper_command=self.command,disable_or_power_command=False))
    def await_camera_frame_clocked(self,deadline_ns):
        assert self._gap_active and self.controller_time_ns()<=deadline_ns
        self.phase='camera_gap_hold'
        while self.controller_time_ns()<deadline_ns:
            self.joint_feedback()
            if self._last_source_step is None or self.steps-self._last_source_step>=50:
                if self.controller_time_ns()+22_000_000>deadline_ns:self.step();continue
                packet=self._source(self.phase,'explicit_clocked')
                if packet is not None:return packet
            else:self.step()
        return None
    def compute_camera_signature_clocked(self,function,deadline_ns):
        start=self.controller_time_ns();value=function()
        cost=self.fixture.get('recovery_service_ns',40_000_000);ticks=ceil_ticks(cost);target=start+ticks*2_000_000
        row=dict(start_ns=start,nominal_end_ns=target,deadline_ns=deadline_ns,synthetic_cost_ns=cost,scheduled_ticks=ticks,status='RUNNING')
        self.bounded_services.append(row)
        try:
            while self.controller_time_ns()<min(target,deadline_ns):self.step()
        except BaseException as exc:row.update(status='ABORTED_JOINT_OR_CONTROL',end_ns=self.controller_time_ns(),error=type(exc).__name__+': '+str(exc));raise
        complete=self.controller_time_ns()==target
        row.update(status='COMPLETED' if complete else 'ABORTED_AT_CONTROLLER_DEADLINE',end_ns=self.controller_time_ns(),result_usable=complete)
        return value,complete
