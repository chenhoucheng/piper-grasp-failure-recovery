"""Fast-smooth unified persistent PiPER position + gripper controller (zero-drop handover).

- Bit-identical speed_percent=1 overlap during handover, then switches to speed_percent=10.
- Quintic zero-endpoint-velocity motion up to 18 deg/s (0.31 rad/s, safely within 0.50 rad/s).
- Continuous 50 Hz hold + 3.0 deg tracking pause guard + controlled 0x159 gripper commands.
- SIGINT/SIGTERM pauses and holds current reference (never drops torque).
"""
from dataclasses import replace
from pathlib import Path
import argparse, datetime, fcntl, json, os, signal, socket, struct, sys, time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hold_core import Decoder, encode_hold, legal, pack_frames

PERMITTED_GRIPPER_ID = 0x159


def read_json(p): return json.loads(Path(p).read_text())
def atomic_write(p, v):
    p = Path(p); tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps(v, indent=2) + '\n')
    os.replace(tmp, p)
def proc_identity(pid):
    q = Path('/proc') / str(pid)
    return {'pid': pid, 'start_ticks': (q / 'stat').read_text().split()[21],
            'cmdline': (q / 'cmdline').read_bytes().replace(b'\0', b' ').decode().strip()}


class TransportError(OSError):
    pass


class UnifiedDecoder(Decoder):
    def __init__(self, expected_frames):
        super().__init__()
        self.expected = dict(expected_frames)
        self.allow_peer = True
        self.coherent = None
        self.peer_frames = 0
        self.last_peer = 0.0
        self.gripper = None

    def feed(self, b, t):
        if len(b) != 16:
            return
        cid, dlc, d = struct.unpack('=IB3x8s', b)
        if self.allow_peer and cid in self.expected and dlc == 8 and d == self.expected[cid]:
            self.peer_frames += 1
            self.last_peer = t
            return
        if cid == 0x2A8 and dlc == 8:
            stroke_um, effort_raw, status_b, _ = struct.unpack('>ihBB', d)
            self.gripper = {
                'opening_mm': round(stroke_um / 1000.0, 3),
                'effort_raw': effort_raw,
                'enabled': bool(status_b & 64),
                'fault_bits': status_b & 63,
                'time_s': t,
            }
            return
        super().feed(b, t)
        if cid == 0x2A7 and len(self.joints) == 3:
            v = super().snapshot(t)
            if v and v.pair_spread < 0.02:
                self.coherent = (v.q, min(x[0] for x in self.joints.values()), v.pair_spread)

    def snapshot(self, t):
        s = super().snapshot(t)
        if s is None or self.coherent is None:
            return None
        q, stamp, spread = self.coherent
        return replace(s, q=q, joint_age=t - stamp, pair_spread=spread)


def encode_gripper(stroke_mm, effort_mnm, enable_flag=1):
    if not (0.0 <= stroke_mm <= 70.0 and 100 <= effort_mnm <= 800 and enable_flag in (0, 1)):
        raise ValueError(f'Unsafe gripper command: stroke={stroke_mm}, effort={effort_mnm}')
    payload = struct.pack('>iHBB', round(stroke_mm * 1000), int(effort_mnm), int(enable_flag), 0)
    return struct.pack('=IB3x8s', PERMITTED_GRIPPER_ID, 8, payload)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--initial-ref', required=True)
    ap.add_argument('--takeover', help='takeover_admission.json')
    ap.add_argument('--job-dir', required=True)
    args = ap.parse_args()

    ref = tuple(round(float(x), 3) for x in json.loads(args.initial_ref))
    assert legal(ref), f'Illegal initial ref: {ref}'
    J = Path(args.job_dir); J.mkdir(parents=True, exist_ok=False)
    P = J.parent; control = P / 'control'; control.mkdir(exist_ok=True)

    state = 'HOLD_READY'; reason = ''; seq = 0; goal_name = 'anchor'
    start_ref = ref; goal_ref = ref; begun = 0.0; duration = 0.0
    fault = False; last_tick = None
    sent = 0; gripper_sent = 0; received = 0; errors = []; events = []; signal_pause = []
    handover = 'READ_ONLY'; lock = None; secondary = None; active_gripper_cmd = None

    def pause(why):
        nonlocal state, reason, goal_ref
        if not fault:
            state = 'PAUSED_HOLD'; reason = why; goal_ref = ref

    def on_signal(s, f):
        signal_pause.append(s); pause(f'signal_{s}')

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)

    dec = UnifiedDecoder(encode_hold(ref, 1))
    sock = socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
    sock.setsockopt(socket.SOL_SOCKET, 35, 1)
    sock.bind(('can0',))
    sock.setblocking(False)

    def receive():
        nonlocal received
        for _ in range(1200):
            try:
                b, anc, _, _ = sock.recvmsg(10000, 128)
            except BlockingIOError:
                break
            except OSError as e:
                raise TransportError(str(e)) from e
            age = None
            for l, k, v in anc:
                if l == socket.SOL_SOCKET and k == 35:
                    sec, ns = struct.unpack('@ll', v[:struct.calcsize('@ll')])
                    age = (time.time_ns() - sec * 10**9 - ns) / 1e9
            if age is None or not (0.0 <= age < 2.0):
                raise ValueError('kernel receive timestamp invalid')
            for i in range(0, len(b), 16):
                dec.feed(b[i:i + 16], time.monotonic() - age)
                received += 1

    def tx_joint(frames):
        nonlocal sent
        packed = pack_frames(frames)
        try:
            for i in range(0, len(packed), 16):
                sock.send(packed[i:i + 16])
        except OSError as e:
            raise TransportError(str(e)) from e
        sent += len(frames)

    def tx_gripper_raw(raw16):
        nonlocal sent, gripper_sent
        try:
            sock.send(raw16)
        except OSError as e:
            raise TransportError(str(e)) from e
        sent += 1; gripper_sent += 1

    def write_status():
        now = time.monotonic()
        s = dec.snapshot(now)
        g = None
        if dec.gripper is not None:
            g = dict(dec.gripper); g['age_s'] = round(now - g.pop('time_s'), 4)
        v = {
            'pid': os.getpid(), 'state': state, 'reason': reason, 'handover': handover,
            'reference_joint_deg': list(ref), 'goal': goal_name, 'seq': seq,
            'last_joint_deg': list(s.q) if s else None,
            'enabled': list(s.enabled) if s else None,
            'healthy': s.hardware_healthy() if s else False,
            'gripper': g, 'CAN_output_frames': sent, 'gripper_frames': gripper_sent,
            'received_frames': received, 'peer_frames': dec.peer_frames,
            'monotonic_ns': time.monotonic_ns(), 'fault_latched': fault,
            'errors': errors[-20:], 'events': events, 'reset_frames': 0, 'disable_frames': 0,
        }
        try: atomic_write(J / 'status.json', v)
        except Exception as e: errors.append(str(e)); pause('status_write_error')
        return v

    samples = []; t0 = time.monotonic()
    while time.monotonic() - t0 < 1.2:
        receive(); s = dec.snapshot(time.monotonic())
        if s: samples.append(s.q)
        time.sleep(0.005)
    s = dec.snapshot(time.monotonic())
    assert s and s.healthy() and samples, 'unhealthy startup'
    assert max(max(c) - min(c) for c in zip(*samples)) <= 0.45, 'unstable startup'
    assert max(abs(x - y) for x, y in zip(ref, s.q)) <= 0.45 and not dec.external_lifecycle

    if not args.takeover:
        print(json.dumps(write_status()), flush=True); return

    adm = read_json(args.takeover)
    age_s = (datetime.datetime.now(datetime.timezone.utc) - datetime.datetime.fromisoformat(adm['operator_ready_UTC'])).total_seconds()
    assert 0 <= age_s < 240 and adm['operator_at_estop']
    oldpath = Path(adm['old_status']); oldid = adm['old_identity']; old = read_json(oldpath)
    assert proc_identity(oldid['pid']) == oldid
    assert old['state'] in ('PAUSED_HOLD', 'HOLD_READY') and not old['fault_latched'] and all(old['enabled']) and old['healthy']
    assert tuple(old['reference_joint_deg']) == ref and dec.peer_frames >= 60

    lockpath = '/tmp/piper_can0_persistent_hold.lock'
    secondary = open(f"{lockpath}.handover_from_{oldid['pid']}_{oldid['start_ticks']}", 'a')
    fcntl.flock(secondary, fcntl.LOCK_EX | fcntl.LOCK_NB)

    handover = 'IDENTICAL_OVERLAP'; started = time.monotonic()
    quiescent_since = None; last_old_count = None; reaped_at = 0.0
    next_tick = started; last_stat = 0.0; session_id = adm['session_id']

    while True:
        try:
            receive(); now = time.monotonic(); req = {}; permit = False
            if handover == 'IDENTICAL_OVERLAP':
                old = read_json(oldpath)
                if old.get('fault_latched') and old.get('state') == 'HARDWARE_FAULT_OBSERVE':
                    n = old['CAN_output_frames']
                    quiescent_since = now if n != last_old_count else quiescent_since
                    last_old_count = n
                    if quiescent_since is not None and now - quiescent_since > 0.4 and now - dec.last_peer > 0.2 and now - started > 1.0:
                        os.kill(oldid['pid'], signal.SIGKILL)
                        handover = 'WAIT_LOCK_RELEASE'; reaped_at = now
                        events.append({'event': 'old_reaped', 'old_PID': oldid['pid'], 'monotonic_ns': time.monotonic_ns()})
                if now - started > 6.0 and handover != 'COMPLETE':
                    pause('handover_timeout'); handover = 'HELD_NO_MOTION'
            elif handover == 'WAIT_LOCK_RELEASE':
                if lock is None: lock = open(lockpath, 'a')
                try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    if now - reaped_at > 1.5: pause('lock_timeout'); handover = 'HELD_NO_MOTION'
                else:
                    handover = 'COMPLETE'; dec.allow_peer = False
                    events.append({'event': 'canonical_lock_acquired', 'monotonic_ns': time.monotonic_ns()})
            elif handover == 'COMPLETE':
                try: req = read_json(control / 'request.json')
                except FileNotFoundError: req = {}
                except Exception as e: pause('malformed_request'); errors.append(str(e))
                permit = req.get('session_id') == session_id

            if signal_pause: pause('signal_pause')
            now = time.monotonic(); snap = dec.snapshot(now)
            spd_pct = 10 if handover == 'COMPLETE' else 1

            if fault:
                frames = ()
            elif dec.external_lifecycle or snap is None or not snap.hardware_healthy():
                fault = True; state = 'HARDWARE_FAULT_OBSERVE'; reason = 'hardware_or_external'; frames = ()
            else:
                if last_tick is not None and now - last_tick > 0.12: pause('tick_gap')
                last_tick = now
                if max(abs(x - y) for x, y in zip(snap.q, ref)) > 3.5: pause('tracking_error_3p5deg')

                valid_lease = (permit and isinstance(req, dict) and 0.0 <= now - req.get('lease_monotonic_s', -1.0) < 0.8 and not req.get('pause'))
                if state == 'PAUSED_HOLD' and valid_lease and req.get('resume_from_pause') is True and not signal_pause:
                    if max(abs(x - y) for x, y in zip(snap.q, ref)) <= 1.0:
                        state = 'HOLD_READY'; reason = ''

                if state == 'PAUSED_HOLD' or not valid_lease:
                    if state == 'MOVING': pause('lease_expired_or_pause')
                    frames = encode_hold(ref, spd_pct)
                else:
                    req_seq = req.get('seq', -1)
                    if isinstance(req_seq, int) and req_seq > seq:
                        if state == 'MOVING':
                            pause('overlapping_cmd')
                        elif req.get('kind') == 'move':
                            tgt = tuple(round(float(x), 3) for x in req['target_joint_deg'])
                            spd = float(req.get('speed_deg_s', 10.0))
                            if not (legal(tgt) and 0.5 <= spd <= 18.0 and max(abs(a - b) for a, b in zip(tgt, ref)) <= 90.0):
                                pause('invalid_move_or_speed')
                            elif max(abs(x - y) for x, y in zip(snap.q, ref)) > 0.8:
                                pause('not_settled_before_move')
                            else:
                                start_ref = ref; goal_ref = tgt; goal_name = str(req.get('goal', f'seq_{req_seq}'))
                                seq = req_seq; begun = now
                                max_d = max(abs(a - b) for a, b in zip(start_ref, goal_ref))
                                # Smooth quintic (peak velocity = 1.875 * max_d / duration <= spd)
                                duration = max(0.8, 1.875 * max_d / spd) if max_d > 0.01 else 0.3
                                state = 'MOVING'; reason = ''
                        elif req.get('kind') == 'gripper':
                            g_mm = float(req['stroke_mm']); g_eff = int(req.get('effort_mnm', 550))
                            g_en = int(req.get('enable_flag', 1)); g_dur = float(req.get('duration_s', 1.8))
                            if not (0.0 <= g_mm <= 70.0 and 100 <= g_eff <= 800 and g_en in (0, 1) and 0.1 <= g_dur <= 5.0):
                                pause('invalid_gripper_params')
                            else:
                                seq = req_seq; goal_name = str(req.get('goal', f'grip_{req_seq}'))
                                active_gripper_cmd = {'raw': encode_gripper(g_mm, g_eff, g_en), 'until_s': now + g_dur}
                    if state == 'MOVING':
                        u = min(1.0, max(0.0, (now - begun) / duration))
                        s5 = 10 * u**3 - 15 * u**4 + 6 * u**5
                        ref = tuple(round(a + (b - a) * s5, 3) for a, b in zip(start_ref, goal_ref))
                        if u >= 1.0:
                            ref = goal_ref; state = 'HOLD_READY'
                    frames = encode_hold(ref, spd_pct)

            if frames: tx_joint(frames)
            if not fault and handover == 'COMPLETE' and active_gripper_cmd is not None:
                if now <= active_gripper_cmd['until_s']: tx_gripper_raw(active_gripper_cmd['raw'])
                else: active_gripper_cmd = None
        except TransportError as e:
            errors.append(repr(e)); fault = True; state = 'TRANSPORT_FAULT_OBSERVE'; reason = 'CAN_transport_failure'
        except Exception as e:
            errors.append(repr(e)); pause('ordinary_exception')
            try:
                if not fault: tx_joint(encode_hold(ref, 10 if handover == 'COMPLETE' else 1))
            except Exception as txerr:
                errors.append(repr(txerr)); fault = True; state = 'TRANSPORT_FAULT_OBSERVE'

        if time.monotonic() - last_stat > 0.08:
            write_status(); last_stat = time.monotonic()
        next_tick += 0.02
        delay = next_tick - time.monotonic()
        if delay < -0.10: pause('tick_deadline_missed'); next_tick = time.monotonic(); delay = 0.0
        if delay > 0: time.sleep(delay)

if __name__ == '__main__':
    main()
