"""Future full-motion sensor adapter;not used in the frozen pose8 cohort."""
from pathlib import Path
import gzip,hashlib,json
from simulation.open_tabletop.clocked_full_bridge_v3 import ClockedFullBridgeV3
from simulation.open_tabletop.phase_joint_fault import PhaseJointFault

class MotionFaultBridge(ClockedFullBridgeV3):
    def __init__(self,spec):
        self.phase_joint_fault=PhaseJointFault(spec['joint_fault'])
        super().__init__(spec)

    def step(self):
        self.phase_joint_fault.before_control(self.phase,self.steps,self.fixture,self.transport)
        return super().step()

    def finish(self,outcome,actor):
        super().finish(outcome,actor)
        from simulation.open_tabletop.run import REPORT
        f=self.output/'private_phase_joint_fault.json.gz'
        with gzip.open(f,'wt',encoding='utf8') as z:json.dump(self.phase_joint_fault.records,z,separators=(',',':'))
        p=REPORT/self.output.name/'result.json';r=json.loads(p.read_text(encoding='utf8'))
        r.update(private_phase_joint_fault=dict(filename=f.name,sha256=hashlib.sha256(f.read_bytes()).hexdigest(),records=len(self.phase_joint_fault.records)),
            motion_fault_profile=self.spec['motion_fault_profile'],injection_scope='private sensor backend only;motor PI and policy thresholds unchanged',
            full_motion_fault_validation_complete=False,overall_hardware_admission=False)
        p.write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf8')
