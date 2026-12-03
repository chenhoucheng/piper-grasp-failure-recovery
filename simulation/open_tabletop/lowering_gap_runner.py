"""Private phase-clock outages and per-hold IDs; policy receives no schedule."""
from pathlib import Path
import argparse,json,sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from simulation.open_tabletop.burst_recovery_runner import BurstRecoveryBridge
from simulation.open_tabletop.visibility_budget_runner import FeedbackHoldBridge
from simulation.open_tabletop.camera_gap_recovery import CameraStreamGap
from simulation.open_tabletop.stage_camera_recovery import StageCameraUnknown
from simulation.open_tabletop.run import REPORT


class StageGapBridge(BurstRecoveryBridge):
    def __init__(self,spec):
        self.phase_anchors={};self._scheduled_phases={x['phase'] for x in spec['outages']};self.active_hold_id=None
        super().__init__(spec)

    def step(self):
        if self.phase in self._scheduled_phases and self.phase not in self.phase_anchors:self.phase_anchors[self.phase]=self.steps
        return super().step()

    def _source(self,phase,consumer):
        packet=FeedbackHoldBridge.observe(self,phase);m=packet.meta;source_step=m['rgb_time_ns']//2_000_000
        self._last_source_step=source_step
        ids=[i for i,x in enumerate(self.spec['outages']) if x['phase'] in self.phase_anchors
             and x['delay_ticks']<=source_step-self.phase_anchors[x['phase']]<x['delay_ticks']+x['duration_ticks']]
        dropped=bool(ids)
        if dropped:self._eligible+=1
        else:self._last_delivery_ns=m['rgb_time_ns'];self._last_packet=packet
        self.delivery.append(dict(sequence=m['sequence'],frame_id=m['frame_id'],source_ns=m['rgb_time_ns'],
            ready_ns=self.steps*2_000_000,channel_delivered=not dropped,consumer=consumer,eligible=dropped,
            eligible_ordinal=self._eligible if dropped else None,private_outage_ids=ids))
        return None if dropped else packet

    def _check_age(self):
        if not self._gap_active and self._last_delivery_ns is not None and self.steps*2_000_000-self._last_delivery_ns>300_000_000:
            feedback=self.joint_feedback();self.active_hold_id=len(self.joint_only_holds);feedback['hold_id']=self.active_hold_id
            self.reference=np.array(feedback['q_deg']);self._gap_active=True
            row=dict(kind='JOINT_ONLY_CAMERA_AGE_HOLD',hold_id=self.active_hold_id,time_s=self.steps*.002,
                phase=self.phase,measured_joint_sample_id=feedback['sample_id'],joint_time_ns=feedback['time_ns'],
                source_frame_id=self._last_packet.meta['frame_id'],source_ns=self._last_delivery_ns,
                reference_deg=self.reference.tolist(),gripper_command_unchanged=True)
            self.actions.append(row);self.joint_only_holds.append(row)
            raise CameraStreamGap(self._last_packet,feedback)

    def release_camera_hold(self):
        super().release_camera_hold();self.actions[-1]['hold_id']=self.active_hold_id;self.active_hold_id=None

    def finish(self,outcome,actor):
        super().finish(outcome,actor)
        p=REPORT/self.output.name/'result.json';r=json.loads(p.read_text())
        r.update(private_phase_anchors=self.phase_anchors,controller='late descent retraction and closed-grip lowering recovery',
                 terminal_hold_s=1. if outcome=='STAGE_CAMERA_GAP_UNKNOWN' else 0.)
        p.write_text(json.dumps(r,indent=2),encoding='utf8')


def main():
    from simulation.open_tabletop.lowering_gap_task import task
    from simulation.open_tabletop.transport_scene_actor import TransportActor
    from simulation.sensor_only.rgb_relative_tracking import finger_search_rois
    parser=argparse.ArgumentParser();parser.add_argument('--scenario',required=True)
    spec=json.loads(Path(parser.parse_args().scenario).read_text())
    assert spec['mode']=='normal' and spec['sensor_fault']=='none' and spec['down_force_n']==spec['placement_force_n']==spec['roll_torque_nm']==0
    assert all(x['phase'] in ['descend','place_lowering'] and x['duration_ticks'] in [400,4000] for x in spec['outages'])
    bridge=StageGapBridge(spec)
    for p in sorted(Path(__file__).parent.glob('*.py')):(bridge.output/'source'/p.name).write_bytes(p.read_bytes())
    actor=TransportActor(bridge.cal,finger_search_rois(bridge.cal,json.loads((REPORT/'known_robot.json').read_text())))
    outcome=None
    try:outcome=task(bridge,actor)
    except StageCameraUnknown:outcome='STAGE_CAMERA_GAP_UNKNOWN'
    except BaseException as exc:
        outcome=type(exc).__name__+': '+str(exc)
        import traceback;traceback.print_exc()
    finally:
        try:
            if outcome=='STAGE_CAMERA_GAP_UNKNOWN':bridge.wait(1.,'stage_gap_terminal_hold',None)
        except BaseException as exc:outcome='TERMINAL_HOLD_ERROR: '+str(exc)
        finally:bridge.finish(outcome,actor)


if __name__=='__main__':main()
