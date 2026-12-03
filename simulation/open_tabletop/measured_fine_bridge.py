"""Isolated measured-service + adoption observer, fixed original Actor/task."""
from pathlib import Path
import gzip,hashlib,json
from simulation.open_tabletop.reference_adoption import AdoptionMixin
from simulation.open_tabletop.measured_service_bridge import MeasuredServiceMixin
from simulation.open_tabletop.causal_fine_bridge import CausalFineBridge
from simulation.open_tabletop.run import REPORT


class MeasuredFineBridge(AdoptionMixin,MeasuredServiceMixin,CausalFineBridge):
    def finish(self,outcome,actor):
        self.finalize_adoption_status();super().finish(outcome,actor)
        artifacts={}
        for key,filename,rows in [('reference_adoptions','reference_adoptions.json.gz',self.adoptions),('measured_compute_services','measured_compute_services.json.gz',self.compute_services)]:
            f=self.output/filename
            with gzip.open(f,'wt',encoding='utf8') as stream:json.dump(rows,stream,separators=(',',':'))
            artifacts[key]=dict(filename=filename,sha256=hashlib.sha256(f.read_bytes()).hexdigest(),rows=len(rows))
        p=REPORT/self.output.name/'result.json';r=json.loads(p.read_text())
        r.update(**artifacts,compute_timing='measured function wall_ns rounded up to2ms; compute minimum elapsed wait retains nested camera/monitor services and records extra elapsed; rendering/archive/physics cost excluded',
            causal_scope='periodic measured monitor service before result admission/reference writing; next successful control adoption separately journaled; no asynchronous camera or hardware timing claim',
            matched_service=dict(mode='measured_function_minimum_elapsed',compute_ticks=None,monitor_ticks=None,control_dt_s=.002,capture_declared_ns=22_000_000,real_time_claim=False,
                wall_overruns=sum(c['wall_ns']>c['scheduled_ticks']*2_000_000 for c in r['computations']),old_fixed_budget_overruns=sum(c['wall_ns']>(120_000_000 if c['kind']=='compute' else 4_000_000) for c in r['computations'])),
            actual_function_wall_charged=True,baseline_promotion=False,overall_acceptance=False)
        p.write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf8')
