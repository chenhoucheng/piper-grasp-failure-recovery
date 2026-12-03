"""Candidate evaluation entry point, reusing the frozen lowering-gap policy.

All scenario/fault and resource handling stays in the private backend.
This entry point is prepared, not claimed dynamically validated by static QA.
"""
from pathlib import Path
import argparse, json, shutil, sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))


def validate(spec):
    assert spec['evaluation_condition'] in ['normal','empty','slip','misplaced']
    assert spec['mode'] in ['normal','empty']
    assert abs(spec['dx_m'])<=.02 and abs(spec['dy_m'])<=.02 and abs(spec['yaw_deg'])<=20
    assert spec['initial_resting_height_m']==.032 and spec['roll_torque_nm']==0
    assert spec['sensor_fault']=='none' and spec['sensor_fault_ticks']==0
    assert spec['receiver']=='periodic' and spec['drop_every']==0 and spec['burst_ticks']==0 and spec['outages']==[]
    assert spec['placement_force_axis_deg']==90 and spec['placement_force_delay_ticks']==100 and spec['placement_force_duration_ticks']==80
    expected={'normal':('normal',0.,0.),'empty':('empty',0.,0.),'slip':('normal',2.,0.),'misplaced':('normal',0.,.35)}
    assert (spec['mode'],spec['down_force_n'],spec['placement_force_n'])==expected[spec['evaluation_condition']]
    assert spec['planned_raw_cap_bytes']==800_000_000
    return True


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
    assert shutil.disk_usage(info['root']).free>=1_350_000_000+spec['planned_raw_cap_bytes']+100_000_000, 'INSUFFICIENT_SPACE_BEFORE_EPISODE'
    bridge=StageGapBridge(spec);bridge.storage_reserve_bytes=1_350_000_000
    for p in Path(__file__).parent.glob('*.py'):(bridge.output/'source'/p.name).write_bytes(p.read_bytes())
    known=json.loads((REPORT/'known_robot.json').read_text(encoding='utf8'))
    actor=TransportActor(bridge.cal,finger_search_rois(bridge.cal,known));outcome=None
    try:outcome=task(bridge,actor)
    except StageCameraUnknown:outcome='STAGE_CAMERA_GAP_UNKNOWN'
    except BaseException as exc:
        outcome=type(exc).__name__+': '+str(exc)
        import traceback;traceback.print_exc()
    finally:
        bridge.finish(outcome,actor)
        used=sum(p.stat().st_size for p in bridge.output.rglob('*') if p.is_file())
        result_path=REPORT/spec['label']/'result.json';r=json.loads(result_path.read_text(encoding='utf8'))
        r.update(evaluation_entrypoint='candidate full RGBD/q evaluation; faults private',
            evaluation_condition=spec['evaluation_condition'],raw_bytes=used,raw_cap_met=used<=spec['planned_raw_cap_bytes'],
            formal_test_set=False,baseline_promoted=False)
        result_path.write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf8')


if __name__=='__main__':main()
