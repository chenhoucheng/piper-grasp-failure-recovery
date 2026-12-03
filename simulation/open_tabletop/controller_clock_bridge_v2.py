"""Preserve source journal when joint validity fails at a watchdog latch.

The previous clock bridge and failed prefix remain immutable. No fresh-q hold
is manufactured: retain the existing reference until capture finalization.
"""
from simulation.open_tabletop.controller_clock_bridge import ControllerClockBridge
from simulation.sensor_only.joint_timeline import TimelineError

class ControllerClockBridgeV2(ControllerClockBridge):
    def _latch_camera_watchdog(self):
        if self.pending_joint_guard is not None:return
        try:return super()._latch_camera_watchdog()
        except TimelineError as exc:
            if not self._capture_depth:raise
            row=dict(first_observed_ns=self.controller_time_ns(),notification_ns=None,reason=str(exc),inside_capture=True,
                reference_deg=self.reference.tolist(),gripper_command=self.command,stage='INVALID_Q_AT_CAMERA_HOLD_LATCH',
                fresh_q_hold_published=False)
            self.joint_guard_incidents.append(row);self.pending_joint_guard=row
