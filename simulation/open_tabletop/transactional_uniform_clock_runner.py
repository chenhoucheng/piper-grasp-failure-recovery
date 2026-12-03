"""Actual-cost normal and misplacement completion of the four-condition clock cohort."""
from pathlib import Path
import argparse,json,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))


def validate(spec):
    assert spec['evaluation_condition'] in ['normal','misplaced']
    assert abs(spec['dx_m'])<=.02 and abs(spec['dy_m'])<=.02 and abs(spec['yaw_deg'])<=20
    assert spec['initial_resting_height_m']==.032 and spec['roll_torque_nm']==0
    assert spec['sensor_fault']=='none' and spec['sensor_fault_ticks']==0
    assert spec['receiver']=='periodic' and spec['drop_every']==spec['burst_ticks']==0 and spec['outages']==[]
    assert spec['placement_force_axis_deg']==90 and spec['placement_force_delay_ticks']==100 and spec['placement_force_duration_ticks']==80
    expected={'normal':('normal',0.,0.),'misplaced':('normal',0.,.35)}
    assert (spec['mode'],spec['down_force_n'],spec['placement_force_n'])==expected[spec['evaluation_condition']]
    assert spec['planned_raw_cap_bytes']==1_200_000_000 and spec['native_step_ps']==15_625_000
    return True


def admission_checks(scenarios):
    for s in scenarios:assert validate(s)
    tests=[]
    for key,value in [('mode','invalid'),('down_force_n',9.),('native_step_ps',62_500_000),('sensor_fault','occlusion'),('outages',[[1,2]]),('dx_m',.03),('yaw_deg',21.),('planned_raw_cap_bytes',800_000_000),('placement_force_axis_deg',0),('receiver','async')]:
        s=dict(scenarios[0],**{key:value})
        try:validate(s)
        except AssertionError:tests.append(dict(field=key,rejected=True))
        else:raise AssertionError('unadmitted condition accepted: '+key)
    return dict(all_passed=True,positive_cases=len(scenarios),negative_cases=len(tests),checks=tests,
        scope='new entrypoint condition admission only; no simulation or policy success claim')


def main():
    from simulation.open_tabletop.transactional_monitor_bridge import TransactionalFineBridge
    from simulation.open_tabletop.causal_monitor_bridge import CausalPublicationUnknown
    from simulation.open_tabletop.complete_visual_evaluation_runner_v2 import attach_clock
    from simulation.open_tabletop.lowering_gap_task import task
    from simulation.open_tabletop.transport_scene_actor import TransportActor
    from simulation.open_tabletop.stage_camera_recovery import StageCameraUnknown
    from simulation.sensor_only.rgb_relative_tracking import finger_search_rois
    from simulation.open_tabletop.run import REPORT
    p=argparse.ArgumentParser();p.add_argument('--scenario',required=True)
    spec=json.loads(Path(p.parse_args().scenario).read_text());validate(spec)
    protocol=json.loads((REPORT/'protocol.json').read_text());assert spec in protocol['scenarios']
    bridge=TransactionalFineBridge(spec)
    for f in Path(__file__).parent.glob('*.py'):(bridge.output/'source'/f.name).write_bytes(f.read_bytes())
    actor=TransportActor(bridge.cal,finger_search_rois(bridge.cal,json.loads((REPORT/'known_robot.json').read_text())))
    clocks=attach_clock(actor,lambda:bridge.steps*2_000_000);outcome=None;terminal_hold=0.
    try:outcome=task(bridge,actor)
    except StageCameraUnknown:outcome='STAGE_CAMERA_GAP_UNKNOWN'
    except CausalPublicationUnknown:
        outcome='CAUSAL_PUBLICATION_UNKNOWN'
        try:bridge.wait(.1,'publication_rejection_terminal_hold',None);terminal_hold=.1
        except BaseException as exc:outcome='REJECTION_TERMINAL_HOLD_ERROR: '+str(exc)
    except BaseException as exc:
        outcome=type(exc).__name__+': '+str(exc)
        import traceback;traceback.print_exc()
    finally:
        bridge.finish(outcome,actor);p=REPORT/spec['label']/'result.json';r=json.loads(p.read_text())
        r.update(event_decision_clock=clocks,raw_bytes=sum(f.stat().st_size for f in bridge.output.rglob('*') if f.is_file()),
            original_failed_gate_retained=True,overall_acceptance=False,baseline_promotion=False,terminal_hold_s=terminal_hold,
            evaluation_condition=spec['evaluation_condition'],sensor_impairment_scope='none',formal_test_set=False,recorded_timing_replayed=False,actual_function_wall_charged=True)
        r['raw_cap_met']=r['raw_bytes']<=spec['planned_raw_cap_bytes'];p.write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf8')


if __name__=='__main__':main()
