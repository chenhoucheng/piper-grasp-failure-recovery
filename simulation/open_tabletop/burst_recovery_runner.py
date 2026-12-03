"""Private bounded whole-packet outages; physics and joint hold keep running."""
from pathlib import Path
import argparse, gzip, hashlib, json, sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from simulation.open_tabletop.complete_recovery_runner import CompleteRecoveryBridge
from simulation.open_tabletop.visibility_budget_runner import FeedbackHoldBridge
from simulation.open_tabletop.camera_gap_recovery import CameraStreamGap
from simulation.open_tabletop.run import REPORT


class BurstRecoveryBridge(CompleteRecoveryBridge):
    def __init__(self, spec):
        super().__init__(spec)
        self._gap_active = False; self._last_packet = None; self.joint_samples = []

    def joint_feedback(self):
        row = dict(sample_id=len(self.joint_samples), time_ns=self.steps * 2_000_000,
                   q_deg=np.degrees(self.data.qpos[:6]).tolist())
        self.joint_samples.append(row)
        return row

    def _source(self, phase, consumer):
        packet = FeedbackHoldBridge.observe(self, phase)
        meta = packet.meta; source_step = meta['rgb_time_ns'] // 2_000_000
        self._last_source_step = source_step
        elapsed = source_step - self.first_transport_step if self.first_transport_step is not None else -1
        dropped = bool(300 <= elapsed < 300 + self.spec['burst_ticks'])
        if dropped: self._eligible += 1
        else: self._last_delivery_ns = meta['rgb_time_ns']; self._last_packet = packet
        self.delivery.append(dict(sequence=meta['sequence'], frame_id=meta['frame_id'], source_ns=meta['rgb_time_ns'],
            ready_ns=self.steps * 2_000_000, channel_delivered=not dropped, consumer=consumer,
            eligible=dropped, eligible_ordinal=self._eligible if dropped else None))
        return None if dropped else packet

    def _check_age(self):
        if not self._gap_active and self._last_delivery_ns is not None and self.steps * 2_000_000 - self._last_delivery_ns > 300_000_000:
            feedback = self.joint_feedback(); self.reference = np.array(feedback['q_deg'])
            self._gap_active = True
            row = dict(kind='JOINT_ONLY_CAMERA_AGE_HOLD', time_s=self.steps * .002,
                measured_joint_sample_id=feedback['sample_id'], joint_time_ns=feedback['time_ns'],
                source_frame_id=self._last_packet.meta['frame_id'], source_ns=self._last_delivery_ns,
                reference_deg=self.reference.tolist(), gripper_command_unchanged=True)
            self.actions.append(row); self.joint_only_holds.append(row)
            raise CameraStreamGap(self._last_packet, feedback)

    def tick(self, callback):
        result = super().tick(callback)
        self._check_age()
        return result

    def await_camera_frame(self, max_wait_s):
        assert self._gap_active and 0 < max_wait_s <= 5.
        end = self.steps + round(max_wait_s / .002)
        self.phase = 'camera_gap_hold'
        while self.steps < end:
            if self._last_source_step is None or self.steps - self._last_source_step >= 50:
                # A source capture is indivisible (22ms), so never start it past the wait budget.
                if self.steps + 11 > end:
                    self.step(); continue
                packet = self._source(self.phase, 'explicit')
                if packet is not None: return packet
            else: self.step()
        return None

    def release_camera_hold(self):
        assert self._gap_active
        self._gap_active = False
        self.actions.append(dict(kind='CAMERA_GAP_HOLD_RELEASED', time_s=self.steps * .002,
                                 gripper_command_unchanged=True))

    def move(self, goal, phase, monitor):
        if self._gap_active: raise RuntimeError('MOTION_DURING_CAMERA_HOLD_REJECTED')
        return super().move(goal, phase, monitor)

    def grip(self, command, seconds, phase, monitor):
        if self._gap_active: raise RuntimeError('GRIP_CHANGE_DURING_CAMERA_HOLD_REJECTED')
        return super().grip(command, seconds, phase, monitor)

    def finish(self, outcome, actor):
        super().finish(outcome, actor)
        path = self.output / 'joint_feedback_samples.json.gz'
        with gzip.open(path, 'wt', encoding='utf8') as f: json.dump(self.joint_samples, f, separators=(',', ':'))
        p = REPORT / self.output.name / 'result.json'; r = json.loads(p.read_text())
        r.update(first_transport_step=self.first_transport_step, camera_hold_active_at_end=self._gap_active,
            joint_feedback_samples=dict(filename=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest()),
            controller='camera/q6 bounded continuous hold and fresh RGB reconfirmation',
            terminal_hold_s=1. if outcome == 'CAMERA_GAP_UNKNOWN' else 0.)
        p.write_text(json.dumps(r, indent=2), encoding='utf8')


def main():
    from simulation.open_tabletop.burst_recovery_task import task
    from simulation.open_tabletop.transport_scene_actor import TransportActor
    from simulation.sensor_only.rgb_relative_tracking import finger_search_rois
    parser = argparse.ArgumentParser(); parser.add_argument('--scenario', required=True)
    spec = json.loads(Path(parser.parse_args().scenario).read_text())
    assert spec['burst_ticks'] in [0, 100, 400, 1000, 4000]
    assert spec['receiver'] == 'periodic' and spec['drop_every'] == 0
    assert spec['mode'] == 'normal' and spec['sensor_fault'] == 'none' and spec['sensor_fault_ticks'] == 0
    assert spec['placement_force_n'] == spec['roll_torque_nm'] == 0 and spec['down_force_n'] in [0., 2.]
    bridge = BurstRecoveryBridge(spec)
    for path in sorted(Path(__file__).parent.glob('*.py')): (bridge.output/'source'/path.name).write_bytes(path.read_bytes())
    actor = TransportActor(bridge.cal, finger_search_rois(bridge.cal, json.loads((REPORT/'known_robot.json').read_text())))
    outcome = None
    try:
        outcome = task(bridge, actor)
        if outcome == 'CAMERA_GAP_UNKNOWN': bridge.wait(1., 'camera_gap_terminal_hold', None)
    except BaseException as exc:
        outcome = type(exc).__name__ + ': ' + str(exc)
        import traceback; traceback.print_exc()
    finally: bridge.finish(outcome, actor)


if __name__ == '__main__': main()
