"""Candidate contact model, closed-grip active observation, lossless archive."""
from pathlib import Path
import argparse
import gzip
import hashlib
import json
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from simulation.open_tabletop.clocked_roll_runner import ClockedRollBridge
from simulation.open_tabletop.run import REPORT
from simulation.open_tabletop.recovery_actor import RecoveryActor
from simulation.open_tabletop.active_recovery_task import task
from simulation.open_tabletop.packet_archive_codec import write_packet_lzma


class RefinedBridge(ClockedRollBridge):
    def __init__(self,spec):
        super().__init__(spec)
        self.storage_reserve_bytes=250000000 if self.output.drive.upper()=='D:' else 1200000000
        self.archive_checks=[]
        assert self.model.pair_solref[0,0]==.001 and self.model.pair_solref[0,1]==1.

    def persist_packet(self,path,packet):
        start=time.perf_counter_ns();check=write_packet_lzma(path,packet)
        self.archive_checks.append(dict(sequence=self.seq,wall_ns=time.perf_counter_ns()-start,**check))

    def finish(self,outcome,actor):
        super().finish(outcome,actor)
        path=self.output/'archive_payload_checks.json.gz'
        with gzip.open(path,'wt',encoding='utf8') as f:json.dump(self.archive_checks,f,separators=(',',':'))
        result_path=REPORT/self.output.name/'result.json';r=json.loads(result_path.read_text(encoding='utf8'))
        r.update(physics_mode='candidate synthetic table/block contact solref=[.001,1], unchanged mass/geometry/friction; control 2ms',
            controller='RecoveryActor + ActiveRecoveryTask',archive_codec='standard NPZ with ZIP_LZMA; same 4 wire fields, no quantization',
            archive_payload_checks=dict(filename=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),packets=len(self.archive_checks)),
            storage_reserve_bytes=self.storage_reserve_bytes,archive_wall_time_excluded_from_virtual_sensor_latency=True)
        result_path.write_text(json.dumps(r,indent=2),encoding='utf8')


def main():
    p=argparse.ArgumentParser();p.add_argument('--scenario',required=True);args=p.parse_args();spec=json.loads(Path(args.scenario).read_text(encoding='utf8'))
    assert spec['mode'] in ['normal','empty'] and spec['down_force_n'] in [0.,2.] and spec['roll_torque_nm'] in [0.,-.004,-.008,-.012]
    bridge=RefinedBridge(spec)
    for name in ['symmetric_actor.py','wrist_actor.py','recovery_actor.py','recovery_perception.py','recovery_task.py','active_recovery_task.py',
                 'active_table_observation.py','early_roll_runner.py','clocked_roll_runner.py','refined_recovery_runner.py','packet_archive_codec.py','model_io.py']:
        (bridge.output/'source'/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    actor=RecoveryActor(bridge.cal);outcome=None
    try:outcome=task(bridge,actor)
    except BaseException as e:
        outcome=type(e).__name__+': '+str(e)
        import traceback;traceback.print_exc()
    finally:bridge.finish(outcome,actor)


if __name__=='__main__':main()
