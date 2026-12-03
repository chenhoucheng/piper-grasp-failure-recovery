"""Same qualified task/servo/guards, with source-relative private q loss."""
from simulation.open_tabletop.bounded_motion_fault_bridge import BoundedMotionFaultBridge
from simulation.open_tabletop.exposure_branch_fault import ExposureBranchFault
class ExposureBranchBridge(BoundedMotionFaultBridge):
    def __init__(self,spec):
        super().__init__(spec)
        assert not self.phase_joint_fault.armed
        self.phase_joint_fault=ExposureBranchFault(spec['joint_fault'])
    def _source(self,phase,consumer):
        self.phase_joint_fault.at_source(phase,self.steps,self.seq,self.fixture,self.transport)
        return super()._source(phase,consumer)
