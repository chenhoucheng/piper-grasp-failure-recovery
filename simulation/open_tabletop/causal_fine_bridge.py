"""Isolated fixed-service causal publication candidate; original sources retained."""
from pathlib import Path
import gzip,hashlib,json
from simulation.open_tabletop.causal_monitor_bridge import CausalMonitorMixin
from simulation.open_tabletop.stream_fine_bridge import StreamFineBridge
from simulation.open_tabletop.run import REPORT


class CausalFineBridge(CausalMonitorMixin,StreamFineBridge):
    def finish(self,outcome,actor):
        super().finish(outcome,actor)
        f=self.output/'causal_monitor_publications.json.gz'
        with gzip.open(f,'wt',encoding='utf8') as stream:json.dump(self.publications,stream,separators=(',',':'))
        p=REPORT/self.output.name/'result.json';r=json.loads(p.read_text())
        r.update(causal_publications=dict(filename=f.name,sha256=hashlib.sha256(f.read_bytes()).hexdigest(),rows=len(self.publications)),
            causal_scope='fixed4ms serialized RGB monitor service; original packet q6 published after service with identity/RGB300ms/q6-30ms admission; no real-time or asynchronous camera claim',
            original_controller_files_unchanged=True,baseline_promotion=False,overall_acceptance=False)
        p.write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf8')
