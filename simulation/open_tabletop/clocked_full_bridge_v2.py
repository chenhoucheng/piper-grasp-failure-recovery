"""Logging-only outer-step correction for a future motion/fault cohort.

The registered pose8 cohort still uses the frozen ClockedFullBridge v1.
No control reference,gripper,clock or sensor threshold changes here.
"""
from pathlib import Path
import json
from simulation.open_tabletop.outer_step_journal import OuterStepJournalMixin
from simulation.open_tabletop.clocked_full_bridge import ClockedFullBridge

class ClockedFullBridgeV2(OuterStepJournalMixin,ClockedFullBridge):
    def finish(self,outcome,actor):
        super().finish(outcome,actor)
        from simulation.open_tabletop.run import REPORT
        f=REPORT/self.output.name/'result.json';r=json.loads(f.read_text(encoding='utf8'))
        r.update(outer_full_guard_journal_version=2,outer_step_correction_scope='log-only;guard and control laws unchanged',
            full_motion_fault_validation_complete=False)
        f.write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf8')
