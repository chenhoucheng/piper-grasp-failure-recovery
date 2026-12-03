"""Versioned watchdog composition and read-only uncertainty-control evidence."""
from pathlib import Path
import gzip,hashlib,json
from simulation.open_tabletop.control_step_watchdog import ControlStepWatchdogMixin
from simulation.open_tabletop.availability_evidence_bridge import AvailabilityEvidenceBridge
from simulation.open_tabletop.run import REPORT

class ControlStepWatchdogBridge(ControlStepWatchdogMixin,AvailabilityEvidenceBridge):
    def __init__(self,*args,**kwargs):
        self.visual_hold_controls=[];self._observer_action_cursor=0;self._observer_visual_hold=False
        super().__init__(*args,**kwargs)

    def step(self):
        result=super().step();before=self._watchdog_control_before
        for a in self.actions[self._observer_action_cursor:]:
            if a['kind']=='FREEZE_REFERENCE' and a['phase'] in ['transport','held_check']:self._observer_visual_hold=True
            if a['kind'] in ['JOINT_PATH_START','GRIPPER_COMMAND']:self._observer_visual_hold=False
        self._observer_action_cursor=len(self.actions)
        if self._observer_visual_hold and not before['gap_active']:
            self.visual_hold_controls.append(dict(before,end_ns=self.steps*2_000_000,native_steps=self._native_count-before['first_native_row_index'],
                actuated_q6_rad=self.data.ctrl[:6].tolist(),actuated_gripper=self.data.ctrl[6].item()))
        return result

    def finish(self,outcome,actor):
        super().finish(outcome,actor);p=REPORT/self.output.name/'result.json';r=json.loads(p.read_text())
        for key,rows in [('control_step_watchdog_events',self.watchdog_events),('visual_hold_controls',self.visual_hold_controls)]:
            f=self.output/(key+'.json.gz')
            with gzip.open(f,'wt',encoding='utf8') as stream:json.dump(rows,stream,separators=(',',':'))
            r[key]=dict(filename=f.name,sha256=hashlib.sha256(f.read_bytes()).hexdigest(),rows=len(rows))
        r.update(watchdog_version='control-step latch; capture-finalization notification',watchdog_guard_ns=300_000_000,
            watchdog_max_control_quantization_ns=2_000_000,original_actor_task_unchanged=True)
        p.write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf8')
