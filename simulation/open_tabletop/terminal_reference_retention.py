"""Cancel an unintegrated path proposal before terminal sensor-UNKNOWN hold.

Only the previously integrated own command is read. No fresh measured-q hold
is manufactured from invalid feedback,no object state is consulted and no
motor power command is introduced.
"""
import numpy as np

class TerminalReferenceRetentionMixin:
    def enter_terminal_unknown(self,reason):
        previous=self.reference.tolist();previous_grip=self.command
        if self.control_journal:
            last=self.control_journal[-1]
            assert last['end_ns']==self.controller_time_ns()
            retained=np.asarray(last['reference_deg'],dtype=float)
            assert retained.shape==(6,) and np.isfinite(retained).all()
            self.reference=retained.copy();self.command=last['gripper_command']
            self.actions.append(dict(kind='TERMINAL_LAST_INTEGRATED_COMMAND_RETAINED',time_s=self.controller_time_ns()/1e9,
                phase=self.phase,reason=reason,reference_before_terminal_selection_deg=previous,gripper_command_before_terminal_selection=previous_grip,
                unintegrated_proposal_canceled=not np.array_equal(previous,self.reference) or previous_grip!=self.command,
                last_integrated_reference_deg=self.reference.tolist(),last_integrated_gripper_command=self.command,
                last_integrated_control_end_ns=last['end_ns'],measured_q_hold_created=False,disable_or_power_command=False))
        else:
            self.actions.append(dict(kind='NO_INTEGRATED_REFERENCE_AVAILABLE_AT_TERMINATION',time_s=self.controller_time_ns()/1e9,
                phase=self.phase,reason=reason,initial_reference_retained=True,measured_q_hold_created=False,disable_or_power_command=False))
        return super().enter_terminal_unknown(reason)
