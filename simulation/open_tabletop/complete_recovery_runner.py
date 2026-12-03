"""Native source-frame delivery loss; direct-mode empty/placement regressions."""
from pathlib import Path
import argparse,gzip,hashlib,json,sys,time
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from simulation.open_tabletop.visibility_budget_runner import FeedbackHoldBridge
from simulation.open_tabletop.run import REPORT


class CompleteRecoveryBridge(FeedbackHoldBridge):
    def __init__(self,spec):
        super().__init__(spec);self.delivery=[];self._last_source_step=None;self._last_delivery_ns=None
        self._eligible=0;self._consumer='explicit';self.joint_only_holds=[]

    def step(self):
        if self.steps>=120_000:raise RuntimeError('DECLARED_240S_COMPLETE_RECOVERY_BUDGET')
        return super().step()

    def _source(self,phase,consumer):
        packet=super().observe(phase);meta=packet.meta;source_step=meta['rgb_time_ns']//2_000_000
        self._last_source_step=source_step;elapsed=source_step-self.first_transport_step if self.first_transport_step is not None else -1
        eligible=(self.spec['receiver']=='periodic' and 300<=elapsed<300+self.spec['loss_window_ticks'])
        if eligible:self._eligible+=1
        dropped=bool(eligible and self.spec['drop_every'] and self._eligible%self.spec['drop_every']==0)
        if not dropped:self._last_delivery_ns=meta['rgb_time_ns']
        self.delivery.append(dict(sequence=meta['sequence'],frame_id=meta['frame_id'],source_ns=meta['rgb_time_ns'],
            ready_ns=self.steps*2_000_000,channel_delivered=not dropped,consumer=consumer,eligible=eligible,
            eligible_ordinal=self._eligible if eligible else None))
        return None if dropped else packet

    def _check_age(self):
        if self._last_delivery_ns is not None and self.steps*2_000_000-self._last_delivery_ns>300_000_000:
            q=np.degrees(self.data.qpos[:6]).copy();self.reference=q.copy()
            row=dict(kind='JOINT_ONLY_CAMERA_AGE_HOLD',time_s=self.steps*.002,joint_time_ns=self.steps*2_000_000,
                q_deg=q.tolist(),gripper_command_unchanged=True)
            self.actions.append(row);self.joint_only_holds.append(row)
            raise RuntimeError('CAMERA_DELIVERY_FRESHNESS_TIMEOUT')

    def _wait_source(self):
        while self._last_source_step is not None and self.steps-self._last_source_step<50:
            self._check_age();self.step()
        self._check_age()

    def observe(self,phase):
        if self.spec['receiver']=='direct':return self._source(phase,self._consumer)
        while True:
            self._wait_source();packet=self._source(phase,'explicit')
            if packet is not None:return packet
            self._check_age()

    def tick(self,callback):
        if self.spec['receiver']=='direct':
            previous=self._consumer;self._consumer='monitor' if callback else 'background'
            try:return super().tick(callback)
            finally:self._consumer=previous
        self._check_age()
        if self._last_source_step is None or self.steps-self._last_source_step>=50:
            packet=self._source(self.phase,'monitor' if callback else 'background')
            if packet is None:return False
            if callback:
                begin=time.perf_counter_ns();stop=callback(packet);wall=time.perf_counter_ns()-begin
                if stop and self.phase in ['transport','held_check']:
                    self.reference=packet.q_deg.copy()
                    self.actions.append(dict(kind='SENSOR_Q_HOLD_REFERENCE',time_s=self.steps*.002,phase=self.phase,
                        source_frame_id=packet.meta['frame_id'],source_ns=packet.meta['joint_time_ns'],
                        reference_deg=self.reference.tolist(),gripper_command_unchanged=True))
                self.computations.append(dict(start_step=self.steps,wall_ns=wall,phase=self.phase,
                    scheduled_ticks=self.monitor_ticks,kind='rgb_monitor'))
                for _ in range(self.monitor_ticks):self.step()
                if stop:
                    self.actions.append(dict(kind='FREEZE_REFERENCE',time_s=self.steps*.002,phase=self.phase,
                        source_frame_id=packet.meta['frame_id'],source_ns=packet.meta['rgb_time_ns'],reference_deg=self.reference.tolist()))
                    self.monitor_stop=True;return True
        return False

    def finish(self,outcome,actor):
        super().finish(outcome,actor)
        path=self.output/'source_delivery.json.gz'
        with gzip.open(path,'wt',encoding='utf8') as file:json.dump(self.delivery,file,separators=(',',':'))
        p=REPORT/self.output.name/'result.json';r=json.loads(p.read_text(encoding='utf8'))
        r.update(source_delivery=dict(filename=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            captured=len(self.delivery),channel_delivered=sum(x['channel_delivered'] for x in self.delivery),
            channel_dropped=sum(not x['channel_delivered'] for x in self.delivery)),
            receiver=self.spec['receiver'],joint_only_holds=self.joint_only_holds,
            delivery_scope='all source frames archived; selected complete packets discarded before actor delivery; no masking or stale-frame substitution')
        p.write_text(json.dumps(r,indent=2),encoding='utf8')


def main():
    from simulation.open_tabletop.transport_fresh_task import task
    from simulation.open_tabletop.transport_scene_actor import TransportActor
    from simulation.sensor_only.rgb_relative_tracking import finger_search_rois
    parser=argparse.ArgumentParser();parser.add_argument('--scenario',required=True)
    spec=json.loads(Path(parser.parse_args().scenario).read_text(encoding='utf8'))
    assert spec['mode'] in ['normal','empty'] and spec['sensor_fault']=='none' and spec['sensor_fault_ticks']==0
    assert spec['placement_force_n'] in [0.,.35] and spec['down_force_n'] in [0.,2.] and spec['roll_torque_nm']==0.
    assert spec['receiver'] in ['direct','periodic'] and spec['drop_every'] in [0,5]
    assert spec['loss_window_ticks']==5000
    bridge=CompleteRecoveryBridge(spec)
    for path in sorted(Path(__file__).parent.glob('*.py')):(bridge.output/'source'/path.name).write_bytes(path.read_bytes())
    actor=TransportActor(bridge.cal,finger_search_rois(bridge.cal,json.loads((REPORT/'known_robot.json').read_text())))
    outcome=None
    try:outcome=task(bridge,actor)
    except BaseException as exc:
        outcome=type(exc).__name__+': '+str(exc)
        import traceback;traceback.print_exc()
    finally:bridge.finish(outcome,actor)


if __name__=='__main__':main()
