"""Four registered functional conditions, unchanged control-step watchdog."""
from pathlib import Path
import argparse,json,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

def validate(s):
    from simulation.open_tabletop.transactional_uniform_clock_runner import validate as normal_placement
    from simulation.open_tabletop.transactional_failure_regression_runner import validate as empty_slip
    condition=s['evaluation_condition'];assert condition in ['normal','empty','slip','misplaced']
    return normal_placement(s) if condition in ['normal','misplaced'] else empty_slip(s)

def checks(scenarios):
    assert {s['evaluation_condition'] for s in scenarios}=={'normal','empty','slip','misplaced'}
    for s in scenarios:assert validate(s)
    mutations=[('mode','invalid'),('down_force_n',9.),('native_step_ps',62_500_000),('sensor_fault','occlusion'),('outages',[dict(phase='transport',delay_ticks=250,duration_ticks=400)]),('dx_m',.03),('yaw_deg',21.),('planned_raw_cap_bytes',800_000_000),('placement_force_axis_deg',0),('receiver','async')]
    for k,v in mutations:
        try:validate(dict(scenarios[0],**{k:v}))
        except AssertionError:pass
        else:raise AssertionError('unexpected admission '+k)
    return dict(passed=True,positive_cases=4,negative_cases=len(mutations),scope='entrypoint admission,not physics integration',new_physics_integrations=0)

def main():
    from simulation.open_tabletop.dual_time_controller_bridge import DualTimeControllerBridge
    from simulation.open_tabletop.dual_time_planning_inputs import attach_current_joint_planning
    from simulation.sensor_only.joint_timeline import TimelineError
    from simulation.open_tabletop.causal_monitor_bridge import CausalPublicationUnknown
    from simulation.open_tabletop.complete_visual_evaluation_runner_v2 import attach_clock
    from simulation.open_tabletop.lowering_gap_task import task
    from simulation.open_tabletop.transport_scene_actor import TransportActor
    from simulation.open_tabletop.stage_camera_recovery import StageCameraUnknown
    from simulation.sensor_only.rgb_relative_tracking import finger_search_rois
    from simulation.open_tabletop.run import REPORT
    parser=argparse.ArgumentParser();parser.add_argument('--scenario',required=True);s=json.loads(Path(parser.parse_args().scenario).read_text());validate(s)
    assert s in json.loads((REPORT/'protocol.json').read_text())['scenarios']
    bridge=DualTimeControllerBridge(s)
    for f in Path(__file__).parent.glob('*.py'):(bridge.output/'source'/f.name).write_bytes(f.read_bytes())
    actor=TransportActor(bridge.cal,finger_search_rois(bridge.cal,json.loads((REPORT/'known_robot.json').read_text())))
    attach_current_joint_planning(actor,bridge.joint_feedback,bridge.planning_joint_inputs)
    for f in (Path(__file__).resolve().parents[1]/'sensor_only').glob('*.py'):
        target=bridge.output/'source'/('sensor__'+f.name);target.write_bytes(f.read_bytes())
    clocks=attach_clock(actor,lambda:bridge.steps*2_000_000);outcome=None;terminal=0.;reason=None
    try:outcome=task(bridge,actor)
    except StageCameraUnknown as e:outcome='STAGE_CAMERA_GAP_UNKNOWN';reason=str(e)
    except (CausalPublicationUnknown,TimelineError) as e:outcome='CAUSAL_PUBLICATION_UNKNOWN';reason=str(e)
    except BaseException as e:
        outcome=type(e).__name__+': '+str(e);reason=outcome
        import traceback;traceback.print_exc()
    finally:
        if outcome in ['STAGE_CAMERA_GAP_UNKNOWN','CAUSAL_PUBLICATION_UNKNOWN','CAMERA_GAP_UNKNOWN','TRANSPORT_STATE_UNKNOWN']:
            try:bridge.wait(.1,'watchdog_terminal_hold',None);terminal=.1
            except BaseException as e:outcome='TERMINAL_HOLD_ERROR: '+str(e)
        from simulation.open_tabletop.dual_time_recording import save_terminal_snapshot
        terminal_snapshot=save_terminal_snapshot(bridge,outcome,actor,clocks)
        bridge.finish(outcome,actor);p=REPORT/s['label']/'result.json';r=json.loads(p.read_text())
        r.update(pre_finalize_controller_snapshot=terminal_snapshot,event_decision_clock=clocks,evaluation_condition=s['evaluation_condition'],terminal_unknown_reason=reason,terminal_hold_s=terminal,
            raw_bytes=sum(f.stat().st_size for f in bridge.output.rglob('*') if f.is_file()),sensor_impairment_scope='none; normal/empty/force-slip/post-release-force placement mechanisms only',
            original_failed_gate_retained=True,formal_test_set=False,overall_acceptance=False,baseline_promotion=False)
        r['raw_cap_met']=r['raw_bytes']<=s['planned_raw_cap_bytes'];p.write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf8')

if __name__=='__main__':main()
