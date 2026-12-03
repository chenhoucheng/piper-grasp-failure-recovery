"""Diagnostic only: same camera/q policy, fixed virtual service times in both arms.

The fixed service times remove host-load timing as a between-step confound.
Actual computation wall times remain recorded. This is not a real-time claim
and cannot replace the previous failed fixed-command numerical gate.
"""
from pathlib import Path
import argparse,json,sys,time
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from simulation.open_tabletop.placement_runner import PlacementBridge
from simulation.open_tabletop.placement_recovery_task import task
from simulation.open_tabletop.recovery_actor import RecoveryActor
from simulation.open_tabletop.run import REPORT


class MatchedLatencyBridge(PlacementBridge):
    compute_ticks=60
    monitor_ticks=2

    def compute(self,function,monitor=None):
        start=time.perf_counter_ns();result=function();elapsed=time.perf_counter_ns()-start
        self.computations.append(dict(start_step=self.steps,wall_ns=elapsed,phase=self.phase,
                                      scheduled_ticks=self.compute_ticks,kind='compute'))
        self.wait(self.compute_ticks*.002,self.phase,monitor)
        return result

    def tick(self,callback):
        if self.steps*.002-self.last_capture>=.10:
            packet=self.observe(self.phase)
            if callback:
                start=time.perf_counter_ns();stop=callback(packet);elapsed=time.perf_counter_ns()-start
                self.computations.append(dict(start_step=self.steps,wall_ns=elapsed,phase=self.phase,
                                              scheduled_ticks=self.monitor_ticks,kind='rgb_monitor'))
                for _ in range(self.monitor_ticks):self.step()
                if stop:
                    self.actions.append(dict(kind='FREEZE_REFERENCE',time_s=self.steps*.002,phase=self.phase,
                        source_frame_id=packet.meta['frame_id'],source_ns=packet.meta['rgb_time_ns'],reference_deg=self.reference.tolist()))
                    self.monitor_stop=True;return True
        return False

    def finish(self,outcome,actor):
        super().finish(outcome,actor)
        p=REPORT/self.output.name/'result.json';r=json.loads(p.read_text(encoding='utf8'))
        r.update(compute_timing='diagnostic fixed virtual service: each explicit compute 120ms; each RGB monitor 4ms; acquisition 22ms; measured wall retained but not charged',
                 matched_service=dict(compute_ticks=self.compute_ticks,monitor_ticks=self.monitor_ticks,control_dt_s=.002,
                     real_time_claim=False,wall_overruns=sum(c['wall_ns']>c['scheduled_ticks']*2_000_000 for c in self.computations)),
                 fixed_command_gate_replaced=False)
        p.write_text(json.dumps(r,indent=2),encoding='utf8')


def main():
    p=argparse.ArgumentParser();p.add_argument('--scenario',required=True)
    spec=json.loads(Path(p.parse_args().scenario).read_text(encoding='utf8'))
    assert spec['label'] in ['placement_normal','placement_slip']
    assert spec['mode']=='normal' and spec['placement_force_n']==spec['roll_torque_nm']==0
    assert spec['down_force_n']==(2. if spec['label']=='placement_slip' else 0.)
    b=MatchedLatencyBridge(spec)
    for name in ['symmetric_actor.py','wrist_actor.py','recovery_actor.py','recovery_perception.py',
                 'recovery_task.py','active_recovery_task.py','active_table_observation.py','early_roll_runner.py',
                 'clocked_roll_runner.py','refined_recovery_runner.py','packet_archive_codec.py','model_io.py',
                 'side_start_runner.py','placement_runner.py','placement_recovery_task.py','placement_decision.py',
                 'matched_latency_runner.py']:
        (b.output/'source'/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    a=RecoveryActor(b.cal);outcome=None
    try:outcome=task(b,a)
    except BaseException as exc:
        outcome=type(exc).__name__+': '+str(exc)
        import traceback;traceback.print_exc()
    finally:b.finish(outcome,a)


if __name__=='__main__':main()
