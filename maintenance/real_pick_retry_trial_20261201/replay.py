"""Replay saved visual evidence through the first-trial decision module."""
import json
from pathlib import Path
import sys

WORK = Path(__file__).resolve().parent
ROOT = WORK.parents[1]
sys.path.insert(0, str(ROOT))

from simulation.open_tabletop.carry_scene_perception import matches_hand
from simulation.open_tabletop.recovery_perception import EDGE_LENGTHS, TABLE_Z
from simulation.real_robot.pick_retry_decision import LiftResult, LiftView, classify_lift, next_pick_step


def lift_windows(events):
    finger_reference = None
    for event in events:
        if event['event'] == 'PRELIFT_RGB_CANDIDATE_REFERENCE':
            finger_reference = event['reference']
        if event['event'] != 'LIFT_VISUAL_CHECK':
            continue
        views = []
        for sample in event['samples']:
            surface = sample['surface']
            signature = sample['hand_signature']
            on_table = abs(surface['bottom_z_m'] - TABLE_Z) <= .004 if surface else None
            follows_fingers = None
            if signature['usable'] and finger_reference is not None:
                follows_fingers, _ = matches_hand(signature, finger_reference)
            views.append(LiftView(signature['frame_id'], on_table, follows_fingers))
        # The archived event is the observation window explicitly recorded after
        # a completed test lift. Live integration must verify that separately.
        result = classify_lift(views, lift_verified=True)
        yield {
            'attempt': event['attempt'] + 1,
            'table_votes': sum(view.on_table is True for view in views),
            'finger_votes': sum(view.follows_fingers is True for view in views),
            'result': result.value,
            'next_step': next_pick_step(result, retries_used=event['attempt']),
            'frame_ids': [view.frame_id for view in views],
        }


def main():
    base = ROOT / 'simulation/training_results/gemini2_wrist_view4_v1_20261125'
    replay = {}
    events_by_case = {}
    for name in ('N2_normal', 'N2_empty', 'N2_slip'):
        path = base / name / 'result.json'
        archived = json.loads(path.read_text(encoding='utf-8-sig'))
        events = archived['events']
        replay[name] = {'source': str(path.relative_to(ROOT)), 'lift_windows': list(lift_windows(events))}
        events_by_case[name] = [event['event'] for event in events]

    assert [win['result'] for win in replay['N2_normal']['lift_windows']] == ['HELD']
    assert [win['result'] for win in replay['N2_empty']['lift_windows']] == ['EMPTY', 'HELD']
    assert replay['N2_empty']['lift_windows'][0]['next_step'] == 'REOBSERVE_AND_REPLAN'
    assert 'RELOCALIZED_FOR_RETRY' in events_by_case['N2_empty']
    assert [win['result'] for win in replay['N2_slip']['lift_windows']] == ['HELD', 'HELD']
    slip_events = events_by_case['N2_slip']
    assert slip_events.index('STOP_AND_REOBSERVE_AFTER_HOLD_LOSS') < slip_events.index('DROPPED_OBJECT_REFOUND_ON_OPEN_TABLE') < slip_events.index('RELOCALIZED_FOR_RETRY')

    blank = [LiftView(str(i), None, None) for i in range(5)]
    table = [LiftView(str(i), True, False) for i in range(5)]
    conflict = [LiftView(str(i), True, True) for i in range(5)]
    guards = {
        'missing_visual_evidence_holds': classify_lift(blank, lift_verified=True) == LiftResult.UNKNOWN,
        'unverified_lift_holds': classify_lift(table, lift_verified=False) == LiftResult.UNKNOWN,
        'conflicting_evidence_holds': classify_lift(conflict, lift_verified=True) == LiftResult.UNKNOWN,
        'repeated_frame_holds': classify_lift([table[0]] * 5, lift_verified=True) == LiftResult.UNKNOWN,
        'second_empty_holds': next_pick_step(LiftResult.EMPTY, retries_used=1) == 'HOLD_RETRY_LIMIT',
    }
    assert all(guards.values())
    receipt = {
        'object_dimensions_mm': [round(1000 * length) for length in EDGE_LENGTHS],
        'scope': 'Archived simulation lift evidence replay. Slip recovery ordering checked in archived events. No new physics run or real hardware integration.',
        'replay': replay,
        'guards': guards,
        'robot_commands_sent': 0,
    }
    (WORK / 'replay_result.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'object_mm': receipt['object_dimensions_mm'], 'lift_verdicts': {
        case: [win['result'] for win in info['lift_windows']] for case, info in replay.items()
    }, 'guards': guards}, indent=2))


if __name__ == '__main__':
    main()
