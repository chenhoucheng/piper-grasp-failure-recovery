"""Unchanged candidate controller plus private actual event-decision clocks."""
from pathlib import Path
import argparse,json,shutil,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from simulation.open_tabletop.complete_visual_evaluation_runner import validate


def attach_clock(actor,clock):
    original=actor.log;records=[]
    def observed(*args,**kwargs):
        original(*args,**kwargs)
        e=actor.events[-1]
        records.append(dict(event_index=len(actor.events)-1,event=e['event'],source_time_ns=e.get('time_ns'),decision_time_ns=int(clock())))
    actor.log=observed
    return records


def main():
    from simulation.open_tabletop.lowering_gap_runner import StageGapBridge
    from simulation.open_tabletop.lowering_gap_task import task
    from simulation.open_tabletop.transport_scene_actor import TransportActor
    from simulation.open_tabletop.stage_camera_recovery import StageCameraUnknown
    from simulation.open_tabletop.run import REPORT
    from simulation.sensor_only.rgb_relative_tracking import finger_search_rois
    a=argparse.ArgumentParser();a.add_argument('--scenario',required=True)
    spec=json.loads(Path(a.parse_args().scenario).read_text(encoding='utf8'));validate(spec)
    info=json.loads((REPORT/'scene_preflight.json').read_text(encoding='utf8'))
    assert shutil.disk_usage(info['root']).free>=2_250_000_000
    bridge=StageGapBridge(spec);bridge.storage_reserve_bytes=1_350_000_000
    for f in Path(__file__).parent.glob('*.py'):(bridge.output/'source'/f.name).write_bytes(f.read_bytes())
    actor=TransportActor(bridge.cal,finger_search_rois(bridge.cal,json.loads((REPORT/'known_robot.json').read_text(encoding='utf8'))))
    clocks=attach_clock(actor,lambda:bridge.steps*2_000_000);outcome=None
    try:outcome=task(bridge,actor)
    except StageCameraUnknown:outcome='STAGE_CAMERA_GAP_UNKNOWN'
    except BaseException as exc:
        outcome=type(exc).__name__+': '+str(exc)
        import traceback;traceback.print_exc()
    finally:
        bridge.finish(outcome,actor)
        path=REPORT/spec['label']/'result.json';r=json.loads(path.read_text(encoding='utf8'))
        used=sum(f.stat().st_size for f in bridge.output.rglob('*') if f.is_file())
        r.update(event_decision_clock=clocks,decision_clock_scope='private logger wrapper after unchanged Actor.log; not a policy input',
            evaluation_condition=spec['evaluation_condition'],raw_bytes=used,raw_cap_met=used<=800_000_000,formal_test_set=False,baseline_promoted=False)
        path.write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf8')


if __name__=='__main__':main()
