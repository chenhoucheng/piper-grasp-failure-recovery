"""Future sensor-fault bridge with last-integrated-reference terminal hold.

This version is not used in the frozen pose8 cohort. It requires a native
probe,nominal control regression and the registered moving-fault cohort.
"""
from simulation.open_tabletop.motion_fault_bridge import MotionFaultBridge
from simulation.open_tabletop.terminal_reference_retention import TerminalReferenceRetentionMixin

class MotionFaultBridgeV2(TerminalReferenceRetentionMixin,MotionFaultBridge):
    pass
