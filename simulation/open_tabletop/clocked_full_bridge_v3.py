"""Future fault-cohort adapter:honest outer-step log and unpaired RGB-D retention.

This adapter is not used in the registered fixed10ms pose8 cohort.
"""
from pathlib import Path
import gzip,hashlib,json
from simulation.open_tabletop.clocked_full_bridge_v2 import ClockedFullBridgeV2
from simulation.open_tabletop.source_frame_preservation import SourceFramePreserver

class ClockedFullBridgeV3(ClockedFullBridgeV2):
    def __init__(self,spec):
        self.source_preserver=None;super().__init__(spec)
        self.source_preserver=SourceFramePreserver(self.output,self.cal,self.calhash)
    def persist_packet(self,path,packet):
        super().persist_packet(path,packet)
        if self.storage_budget is not None:self.storage_budget.before_write(packet.rgb.nbytes+packet.depth_m.nbytes+1048576)
        self.source_preserver.stage(self._staged_frame)
        start=self.visibility_start_step
        self._staged_image_impaired=bool(start is not None and 0<=self.steps-start<self.spec['sensor_fault_ticks'])
    def _source(self,phase,consumer):
        before=self.seq
        try:return super()._source(phase,consumer)
        finally:
            if self.source_preserver is not None:
                path=self.output/'image_only'/f'{before:05d}.npz'
                if path.exists():
                    row=next((x for x in reversed(self.frame_transport) if x['sequence']==before),None)
                    result=self.source_preserver.complete(before,self.output/'packets'/f'{before:05d}.npz',None if row is None else row['alignment'])
                    result['capture_sequence_committed']=self.seq>before
    def finish(self,outcome,actor):
        super().finish(outcome,actor)
        from simulation.open_tabletop.run import REPORT
        f=self.output/'source_frame_preservation.json.gz'
        with gzip.open(f,'wt',encoding='utf8') as z:json.dump(self.source_preserver.records,z,separators=(',',':'))
        p=REPORT/self.output.name/'result.json';r=json.loads(p.read_text(encoding='utf8'))
        r.update(source_frame_preservation=dict(filename=f.name,sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
            retained_unpaired_frames=sum(x['image_only_retained'] for x in self.source_preserver.records)),
            archive_layout='single final RGB-D payload per acquisition:aligned packet or strict unpaired image;temporary image removed only after bitwise payload verification',
            full_motion_fault_validation_complete=False)
        p.write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf8')
