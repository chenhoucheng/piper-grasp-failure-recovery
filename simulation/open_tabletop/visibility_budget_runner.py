"""Freeze to the triggering camera packet's measured q6, never an advancing path point."""
from pathlib import Path
import argparse,json,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from simulation.open_tabletop.transport_runner import TransportVisibilityBridge
from simulation.open_tabletop.run import REPORT


class FeedbackHoldBridge(TransportVisibilityBridge):
    def tick(self,callback):
        def monitor(packet):
            stop=callback(packet)
            if stop and self.phase in ['transport','held_check']:
                self.reference=packet.q_deg.copy()
                self.actions.append(dict(kind='SENSOR_Q_HOLD_REFERENCE',time_s=self.steps*.002,phase=self.phase,
                    source_frame_id=packet.meta['frame_id'],source_ns=packet.meta['joint_time_ns'],
                    reference_deg=self.reference.tolist(),gripper_command_unchanged=True))
            return stop
        return super().tick(monitor if callback else None)

def main():
    from simulation.open_tabletop.transport_fresh_task import task
    from simulation.open_tabletop.transport_scene_actor import TransportActor
    from simulation.sensor_only.rgb_relative_tracking import finger_search_rois
    p=argparse.ArgumentParser();p.add_argument('--scenario',required=True)
    spec=json.loads(Path(p.parse_args().scenario).read_text(encoding='utf8'))
    assert spec['sensor_fault'] in ['none','occlusion','depth_missing']
    assert spec['sensor_fault_ticks'] in [2500,4000]
    assert spec['mode']=='normal' and spec['roll_torque_nm']==spec['placement_force_n']==0 and spec['down_force_n'] in [0.,2.]
    b=FeedbackHoldBridge(spec)
    for path in sorted(Path(__file__).parent.glob('*.py')):
        (b.output/'source'/path.name).write_bytes(path.read_bytes())
    known=json.loads((REPORT/'known_robot.json').read_text(encoding='utf8'))
    a=TransportActor(b.cal,finger_search_rois(b.cal,known));outcome=None
    try:outcome=task(b,a)
    except BaseException as exc:
        outcome=type(exc).__name__+': '+str(exc)
        import traceback;traceback.print_exc()
    finally:b.finish(outcome,a)


if __name__=='__main__':main()
