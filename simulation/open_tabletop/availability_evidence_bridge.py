"""Read-only successful gap-hold control journal; inherited policy unchanged."""
from pathlib import Path
import gzip,hashlib,json
from simulation.open_tabletop.transactional_monitor_bridge import TransactionalFineBridge
from simulation.open_tabletop.run import REPORT

class AvailabilityEvidenceBridge(TransactionalFineBridge):
    def __init__(self,*args,**kwargs):
        self.camera_gap_controls=[];super().__init__(*args,**kwargs)

    def step(self):
        active=getattr(self,'_gap_active',False);start=self.steps*2_000_000;index=getattr(self,'_native_count',0)
        if active:reference=self.reference.tolist();grip=self.command;hold_id=self.active_hold_id
        result=super().step()
        if active:self.camera_gap_controls.append(dict(hold_id=hold_id,start_ns=start,end_ns=self.steps*2_000_000,
            reference_deg=reference,gripper_command=grip,first_native_row_index=index,native_steps=self._native_count-index,
            actuated_q6_rad=self.data.ctrl[:6].tolist(),actuated_gripper=self.data.ctrl[6].item()))
        return result

    def finish(self,outcome,actor):
        super().finish(outcome,actor);f=self.output/'camera_gap_controls.json.gz'
        with gzip.open(f,'wt',encoding='utf8') as stream:json.dump(self.camera_gap_controls,stream,separators=(',',':'))
        p=REPORT/self.output.name/'result.json';r=json.loads(p.read_text())
        r.update(camera_gap_controls=dict(filename=f.name,sha256=hashlib.sha256(f.read_bytes()).hexdigest(),rows=len(self.camera_gap_controls)),
            gap_observer_scope='post-successful-control read-only references/actuator evidence; no online input or controller change',
            synthetic_service_delay_injected=False,recorded_timing_replayed=False,actual_function_wall_charged=True)
        p.write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf8')
