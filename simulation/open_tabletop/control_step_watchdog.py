"""Latch a joint-feedback hold at a control boundary, notify at a safe boundary."""
import numpy as np
from simulation.open_tabletop.camera_gap_recovery import CameraStreamGap

class ControlStepWatchdogMixin:
    def __init__(self,*args,**kwargs):
        self._capture_depth=0;self._pending_camera_gap=None;self.watchdog_events=[]
        super().__init__(*args,**kwargs)

    def _latch_camera_watchdog(self):
        if self._gap_active or self._last_delivery_ns is None:return
        now=self.steps*2_000_000;age=now-self._last_delivery_ns
        if age<=300_000_000:return
        feedback=self.joint_feedback();self.active_hold_id=len(self.joint_only_holds);feedback['hold_id']=self.active_hold_id
        before=self.reference.tolist();self.reference=np.array(feedback['q_deg']);self._gap_active=True
        action=dict(kind='JOINT_ONLY_CAMERA_AGE_HOLD',hold_id=self.active_hold_id,time_s=now/1e9,
            phase=self.phase,measured_joint_sample_id=feedback['sample_id'],joint_time_ns=feedback['time_ns'],
            source_frame_id=self._last_packet.meta['frame_id'],source_ns=self._last_delivery_ns,
            reference_deg=self.reference.tolist(),gripper_command_unchanged=True)
        self.actions.append(action);self.joint_only_holds.append(action)
        rec=getattr(self,'_active_freshness_recovery',None)
        if rec is not None:
            rec['hold_reference_updates'].append(dict(time_ns=now,reference_deg=self.reference.tolist(),publication_id=None,kind='CAMERA_AGE_HOLD_PREEMPTION'))
        self.watchdog_events.append(dict(hold_id=self.active_hold_id,latch_ns=now,source_ns=self._last_delivery_ns,age_ns=age,
            inside_capture=bool(self._capture_depth),first_expected_native_row_index=self._native_count,
            reference_before_deg=before,reference_deg=self.reference.tolist(),gripper_command=self.command,
            notification_ns=None,source_journal_finalized_before_notification=False))
        self._pending_camera_gap=CameraStreamGap(self._last_packet,feedback)

    def _notify_camera_gap(self):
        if self._pending_camera_gap is None or self._capture_depth:return
        error=self._pending_camera_gap;self._pending_camera_gap=None
        self.watchdog_events[-1]['notification_ns']=self.steps*2_000_000
        raise error

    def _check_age(self):
        self._latch_camera_watchdog();self._notify_camera_gap()

    def step(self):
        self._latch_camera_watchdog();self._notify_camera_gap()
        self._watchdog_control_before=dict(start_ns=self.steps*2_000_000,first_native_row_index=self._native_count,
            reference_deg=self.reference.tolist(),gripper_command=self.command,gap_active=self._gap_active)
        return super().step()

    def _source(self,phase,consumer):
        self._capture_depth+=1
        try:packet=super()._source(phase,consumer)
        finally:self._capture_depth-=1
        # The inherited source has completed archival AND its delivery record.
        # Even a restored packet cannot resume the old path after a latched hold.
        if self._pending_camera_gap is not None:
            self.watchdog_events[-1]['source_journal_finalized_before_notification']=True
            self.watchdog_events[-1]['finalized_source_sequence']=self.delivery[-1]['sequence']
            self._notify_camera_gap()
        return packet
