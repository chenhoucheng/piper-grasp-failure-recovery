"""Bound every acquired recording,then retain all data on a budget stop."""
from simulation.open_tabletop.motion_fault_bridge_v2 import MotionFaultBridgeV2
from simulation.open_tabletop.bounded_motion_fault_contract import LIVE_CAP,FINAL_RESERVE

class BoundedMotionFaultBridge(MotionFaultBridgeV2):
    def __init__(self,spec):
        super().__init__(spec)
        self.storage_budget.live_output_limit_bytes=LIVE_CAP
        self.storage_budget.finalization_reserve_bytes=FINAL_RESERVE
        self.storage_budget.poll(force=True)
