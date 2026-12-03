"""Fast, reliable Gemini2 RGB-D (or RGB-only) snapshot helper (ZERO CAN TX)."""
import ctypes, json, sys, threading, time
from pathlib import Path
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / 'observation_sparse'))
import pyorbbecsdk as ob
from time_offset_offline import fk_sdk_dh0
from duck_geometry import inspect_scene

TRIAL = Path(__file__).resolve().parent
BASE = TRIAL.parent
OBS = TRIAL / 'observation_sparse'


def _payload(f):
    n = int(f.get_data_size())
    assert 0 < n < 10_000_000
    cap = f.get_data_pointer()
    fn = ctypes.pythonapi.PyCapsule_GetPointer
    fn.restype = ctypes.c_void_p
    fn.argtypes = [ctypes.py_object, ctypes.c_char_p]
    ptr = fn(cap, b'frame_data_pointer')
    assert ptr
    return ctypes.string_at(ptr, n)


def capture_snapshot(out_dir: Path, tag: str = 'snap', warmup_s: float = 1.1, want_pairs: int = 3, rgb_only: bool = False):
    out_dir.mkdir(parents=True, exist_ok=True)
    owner = json.loads((BASE / 'maintenance/hardware_active_owner.json').read_text())
    st = json.loads(Path(owner['status_path']).read_text())
    q_deg = st['last_joint_deg']
    X = np.array(json.loads((OBS / 'handeye.json').read_text())['T_flange_from_RGB'])
    factory = json.loads((OBS / 'factory_extrinsic.json').read_text())
    T_base_cam = fk_sdk_dh0(q_deg) @ X

    pairs = []
    rgb_prof = dep_prof = None
    last_err = None
    for attempt in range(3):
        ctx = ob.Context()
        devs = ctx.query_devices()
        if devs.get_count() < 1:
            time.sleep(0.4); continue
        dev = devs.get_device_by_index(0)
        pipe = ob.Pipeline(dev)
        cfg = ob.Config()
        cp = pipe.get_stream_profile_list(ob.OBSensorType.COLOR_SENSOR).get_video_stream_profile(1280, 720, ob.OBFormat.MJPG, 30)
        cfg.enable_stream(cp)
        dp = None
        if not rgb_only:
            dp = pipe.get_stream_profile_list(ob.OBSensorType.DEPTH_SENSOR).get_video_stream_profile(640, 400, ob.OBFormat.Y16, 30)
            cfg.enable_stream(dp)
        cfg.set_align_mode(ob.OBAlignMode.DISABLE)
        cfg.set_frame_aggregate_output_mode(ob.OBFrameAggregateOutputMode.DISABLE)
        pipe.disable_frame_sync()

        def prof_dict(p):
            intr = p.as_video_stream_profile().get_intrinsic()
            dist = p.as_video_stream_profile().get_distortion()
            return {
                'intrinsic': {k: getattr(intr, k) for k in ('width', 'height', 'fx', 'fy', 'cx', 'cy')},
                'distortion': {k: getattr(dist, k) for k in ('k1', 'k2', 'k3', 'k4', 'k5', 'k6', 'p1', 'p2')},
                'model': str(dist.model),
            }

        rgb_prof = prof_dict(cp)
        dep_prof = prof_dict(dp) if dp is not None else None

        lock = threading.Lock()
        buf = {'rgb': None, 'dep': None, 'pairs': [], 'last_pair': 0.0, 't0': time.monotonic(), 'err': []}

        def cb(fs):
            if fs is None: return
            try:
                now = time.monotonic()
                cf = fs.get_color_frame()
                df = None if rgb_only else fs.get_depth_frame()
                with lock:
                    if cf is not None:
                        im = cv2.imdecode(np.frombuffer(_payload(cf), np.uint8), cv2.IMREAD_COLOR)
                        if im is not None:
                            buf['rgb'] = (now, im)
                    if df is not None:
                        raw = np.frombuffer(_payload(df), dtype=np.uint16).reshape(df.get_height(), df.get_width()).copy()
                        buf['dep'] = (now, raw, float(df.get_depth_scale()))
                    if now - buf['t0'] >= warmup_s and now - buf['last_pair'] >= 0.15 and len(buf['pairs']) < want_pairs:
                        if rgb_only and buf['rgb'] is not None:
                            buf['pairs'].append((buf['rgb'][1].copy(), None, 1.0))
                            buf['last_pair'] = now
                        elif (not rgb_only) and buf['rgb'] is not None and buf['dep'] is not None:
                            if abs(buf['rgb'][0] - buf['dep'][0]) < 0.35:
                                buf['pairs'].append((buf['rgb'][1].copy(), buf['dep'][1].copy(), buf['dep'][2]))
                                buf['last_pair'] = now
            except Exception as e:
                with lock:
                    buf['err'].append(repr(e))

        pipe.start(cfg, cb)
        try:
            t0 = time.monotonic()
            while time.monotonic() - t0 < warmup_s + 3.5:
                with lock:
                    if len(buf['pairs']) >= want_pairs:
                        break
                time.sleep(0.05)
        finally:
            pipe.stop()

        pairs = buf['pairs']
        last_err = buf['err']
        if pairs:
            break
        time.sleep(0.3)

    assert len(pairs) >= 1, f'Captured 0 pairs after 3 retries, err={last_err}'
    im, raw, scale = pairs[-1]
    cv2.imwrite(str(out_dir / f'{tag}_raw.jpg'), im)
    if raw is not None:
        np.savez_compressed(out_dir / f'{tag}_depth.npz', depth_raw=raw, depth_scale_mm=scale)
        try:
            _, ann = inspect_scene(im, raw, scale, rgb_prof, dep_prof, factory, T_base_cam)
            cv2.imwrite(str(out_dir / f'{tag}_review.jpg'), ann)
        except Exception:
            cv2.imwrite(str(out_dir / f'{tag}_review.jpg'), im)

    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    ymask = (hsv[:, :, 0] >= 15) & (hsv[:, :, 0] <= 42) & (hsv[:, :, 1] >= 90) & (hsv[:, :, 2] >= 70)
    ys2, xs2 = np.nonzero(ymask)
    rgb_2d_duck = None
    if len(xs2) >= 50:
        rgb_2d_duck = {
            'pixel_count': int(len(xs2)),
            'centroid_uv': [round(float(np.mean(xs2)), 1), round(float(np.mean(ys2)), 1)],
            'bbox_xyxy': [int(xs2.min()), int(ys2.min()), int(xs2.max()), int(ys2.max())],
        }
    T_flange = fk_sdk_dh0(q_deg)
    summary = {
        'tag': tag, 'q_deg': q_deg, 'gripper': st.get('gripper'),
        'flange_xyz_m': [round(float(x), 4) for x in T_flange[:3, 3]],
        'tip_135mm_xyz_m': [round(float(x), 4) for x in (T_flange @ np.array([0, 0, 0.135, 1.0]))[:3]],
        'pairs_captured': len(pairs), 'rgb_2d_duck': rgb_2d_duck,
    }
    (out_dir / f'{tag}_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    return summary


if __name__ == '__main__':
    out_dir = Path(sys.argv[1])
    tag = sys.argv[2] if len(sys.argv) > 2 else 'snap'
    rgb_only = ('--rgb-only' in sys.argv)
    print(json.dumps(capture_snapshot(out_dir, tag, rgb_only=rgb_only), indent=2))