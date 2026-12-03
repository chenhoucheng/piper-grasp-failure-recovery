"""PiPER 真机正常抓取与实时失败检测自主恢复脚本（零故障注入，接近竖直 80° 抓姿）。

功能说明：
- 完全不包含任何人为故障注入代码，执行纯净的正常抓取与放置流程。
- 默认采用接近竖直的抓取角度（tilt_deg=10°，即夹爪轴线与桌面成 80°，严格大于 60°），
  在极端边角自动微调至 70°–80°，始终保持接近竖直下抓与轻放。
- 面向真实人为干扰（抓空、搬运滑落、放偏），全程在线检测并自主纠错重抓：
  1. 空抓检测：合爪后即时行程判据 + 试提 +65 mm 前后行程与腕部 RGB 视觉联合判据。
  2. 搬运滑落检测：搬运与下降全程 20 Hz 监控夹爪行程，一旦滑落立即平滑暂停中止当前动作，
     撤回高位巡检位重新扫描桌面并重启抓取；下降放置前追加一次腕部视觉复核。
  3. 放错位置检测：放置撤回巡检位后使用 RGB-D（3D+2D 双判据）验收是否在蓝色小台子上，
     偏离则立刻按实测坐标纠偏重抓；在台子上则等待 1.5 s 二次防抖复核确认稳固完成。
  4. 贴边避障：当小黄鸭紧邻蓝色小台子左右边缘时，自动旋转夹爪 -90° 使两指平行台边抓取。
- 全程通过 request.json 与常驻控制进程交互，绝不断力；完成后平稳归位至低位停靠保持。
"""
import argparse
import datetime
import json
import math
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

TRIAL = Path(__file__).resolve().parent
BASE = TRIAL.parent

sys.path.insert(0, str(TRIAL / 'observation_sparse'))
sys.path.insert(0, str(TRIAL / 'fast_grasp/code'))
sys.path.insert(0, str(TRIAL))
from time_offset_offline import fk_sdk_dh0
from hold_core import legal
from detect_duck_and_blue import detect_scene_objects

# 全局俯视巡检位与安全低位停靠位
Q_SURVEY = [3.805, 64.696, -66.955, -2.463, 62.340, 4.262]
Q_PARK   = [1.479, 0.500, -0.200, 4.382, 18.293, -5.935]

# 抓取姿态参数：tilt_deg 为偏离竖直向下的角度，10° 对应与水平桌面夹角 80°（接近竖直，>60°）
GRASP_TILT_CANDIDATES = (10.0, 12.0, 15.0, 20.0)
TIP_OFFSET_Z = 0.135

# 桌面安全范围与高度参数（米）
DESK_X_MIN, DESK_X_MAX = 0.225, 0.445
DESK_Y_MIN, DESK_Y_MAX = -0.155, 0.175
Z_GRASP_TABLE = 0.005
Z_HOVER = 0.125
LIFT_DELTA_Z = 0.065

# 夹持行程与视觉判定阈值
HOLD_MIN_MM = 12.0
HOLD_MAX_MM = 46.0
SLIP_DEBOUNCE_COUNT = 3  # 20Hz 下连续 3 帧（约 0.15s）确认滑落


def read_json(p):
    return json.loads(Path(p).read_text())


def write_json(p, v):
    p = Path(p)
    tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps(v, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(p)


def is_fresh(s):
    return 0.0 <= (time.monotonic_ns() - s['monotonic_ns']) / 1e9 < 0.6


def max_joint_diff(a, b):
    return max(abs(x - y) for x, y in zip(a, b))


def make_vertical_R(tilt_deg=10.0, yaw_deg=0.0):
    """构造接近竖直向下的末端姿态矩阵。tilt_deg=10° 对应与桌面夹角 80°。"""
    t = math.radians(tilt_deg)
    z = np.array([math.sin(t), 0.0, -math.cos(t)], dtype=float)
    y0 = np.array([0.0, 1.0, 0.0], dtype=float)
    x0 = np.cross(y0, z)
    R0 = np.column_stack([x0, y0, z])
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    return R0 @ Rz


def solve_ik_single(tip_xyz, tilt_deg=10.0, yaw_deg=0.0, q_seed=None):
    target_R = make_vertical_R(tilt_deg, yaw_deg)
    q = np.array(q_seed, dtype=float)
    target_flange = np.array(tip_xyz, dtype=float) - target_R[:, 2] * TIP_OFFSET_Z
    for _ in range(240):
        T = fk_sdk_dh0(q)
        p = T[:3, 3]
        R = T[:3, :3]
        ep = target_flange - p
        er = 0.5 * (
            np.cross(R[:, 0], target_R[:, 0])
            + np.cross(R[:, 1], target_R[:, 1])
            + np.cross(R[:, 2], target_R[:, 2])
        )
        err = np.concatenate([ep * 10.0, er])
        if np.linalg.norm(ep) < 1e-5 and np.linalg.norm(er) < 1e-4:
            break
        J = np.zeros((6, 6), dtype=float)
        dq_eps = 1e-3
        for j in range(6):
            qp = q.copy()
            qp[j] += dq_eps
            Tp = fk_sdk_dh0(qp)
            J[:3, j] = ((Tp[:3, 3] - p) / dq_eps) * 10.0
            dR = (Tp[:3, :3] - R) / dq_eps @ R.T
            J[3:, j] = np.array(
                [dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]]
            ) * 0.5
        q = q + np.clip(J.T @ np.linalg.solve(J @ J.T + 1e-6 * np.eye(6), err), -4.0, 4.0)
    T = fk_sdk_dh0(q)
    tip = (T @ np.array([0.0, 0.0, TIP_OFFSET_Z, 1.0]))[:3]
    pe_mm = float(np.linalg.norm(tip - np.array(tip_xyz, dtype=float)) * 1000.0)
    q_r = [round(float(x), 3) for x in q]
    return q_r, pe_mm, legal(q_r)


def solve_vertical_sequence(xy, z_list, yaw_deg=0.0):
    """为同一 (x, y) 处的竖直序列点统一求解接近竖直（优先 80°，始终 >=70°）的连续 IK 解。"""
    seed0 = (
        [12.0, 96.0, -60.0, -5.0, 45.0, 15.0 + yaw_deg]
        if xy[1] >= 0
        else [-10.0, 96.0, -62.0, 4.0, 45.0, -14.0 + yaw_deg]
    )
    last_err = ''
    for tilt in GRASP_TILT_CANDIDATES:
        qs = []
        seed = seed0
        ok_all = True
        for idx, z_val in enumerate(z_list):
            q_r, pe_mm, ok = solve_ik_single([xy[0], xy[1], z_val], tilt_deg=tilt, yaw_deg=yaw_deg, q_seed=seed)
            if (not ok) or pe_mm > 1.5:
                ok_all = False
                last_err = f'tilt={tilt}, z={z_val}, pe={pe_mm:.2f}mm, ok={ok}, q={q_r}'
                break
            if idx > 0 and max_joint_diff(q_r, qs[-1]) > 55.0:
                ok_all = False
                last_err = f'tilt={tilt}, branch_jump={max_joint_diff(q_r, qs[-1]):.1f}deg'
                break
            qs.append(q_r)
            seed = q_r
        if ok_all:
            return qs, tilt
    raise RuntimeError(f'无法求得接近竖直(>=70°)的合法 IK 解: xy={xy}, z_list={z_list}, yaw={yaw_deg} ({last_err})')


def is_in_desk_bounds(xy):
    x, y = float(xy[0]), float(xy[1])
    return (DESK_X_MIN <= x <= DESK_X_MAX) and (DESK_Y_MIN <= y <= DESK_Y_MAX)


def is_on_blue_platform(duck_det, blue_ref):
    if duck_det is None or 'center_xy_m' not in duck_det:
        return False, {'reason': 'no_3d_duck'}
    dx, dy = duck_det['center_xy_m']
    bx0, by0 = blue_ref['p05_m'][0], blue_ref['p05_m'][1]
    bx1, by1 = blue_ref['p95_m'][0], blue_ref['p95_m'][1]
    in_3d = (bx0 - 0.006 <= dx <= bx1 + 0.006) and (by0 - 0.006 <= dy <= by1 + 0.006)
    u, v = duck_det['uv_centroid']
    ux0, uy0, ux1, uy1 = blue_ref['uv_bbox']
    in_2d = (ux0 - 6 <= u <= ux1 + 6) and (uy0 - 6 <= v <= uy1 + 6)
    return bool(in_3d and in_2d), {'duck_xy': [round(dx, 4), round(dy, 4)], 'in_3d': in_3d, 'in_2d': in_2d}


def choose_grasp_yaw(xy, blue_ref):
    """若目标紧贴蓝色小台子左右边缘，自动旋转夹爪 -90° 沿 X 轴平行台边抓取防擦碰。"""
    edge_left = float(blue_ref['p95_m'][1])
    edge_right = float(blue_ref['p05_m'][1])
    if (edge_left - 0.008 < xy[1] < edge_left + 0.055) or (edge_right - 0.055 < xy[1] < edge_right + 0.008):
        return -90.0
    return 0.0


def evaluate_lift(snap_pre, snap_post, grip_pre, grip_post):
    d_pre = snap_pre.get('rgb_2d_duck') or {}
    d_post = snap_post.get('rgb_2d_duck') or {}
    uv1, uv2 = d_pre.get('centroid_uv'), d_post.get('centroid_uv')
    px1, px2 = int(d_pre.get('pixel_count', 0)), int(d_post.get('pixel_count', 0))
    shift = round(float(math.hypot(uv2[0] - uv1[0], uv2[1] - uv1[1])), 1) if (uv1 and uv2) else None
    ratio = round(px2 / px1, 3) if px1 > 0 else 0.0
    stroke_held = (
        (HOLD_MIN_MM <= grip_pre <= HOLD_MAX_MM)
        and (HOLD_MIN_MM <= grip_post <= HOLD_MAX_MM)
        and (abs(grip_post - grip_pre) <= 10.0)
    )
    vis_held = (px2 >= 500) and (shift is not None and shift < 65.0) and (ratio >= 0.55)
    return {
        'held': bool(stroke_held and vis_held),
        'stroke_held': stroke_held,
        'visual_held': vis_held,
        'grip_pre_mm': grip_pre,
        'grip_post_mm': grip_post,
        'px_pre': px1,
        'px_post': px2,
        'uv_shift_px': shift,
        'pixel_ratio': ratio,
    }


class LiveRobotController:
    def __init__(self, out_dir: Path):
        self.out_dir = out_dir
        self.owner = read_json(BASE / 'maintenance/hardware_active_owner.json')
        self.status_path = Path(self.owner['status_path'])
        self.request_path = Path(self.owner['control_dir']) / 'request.json'
        self.session = self.owner['session_id']
        st = self.check_health()
        self.cur_seq = int(st['seq'])
        if st['state'] == 'PAUSED_HOLD':
            self.resume_if_safe_pause(st)

    def read_status(self):
        return read_json(self.status_path)

    def check_health(self):
        st = self.read_status()
        if st['pid'] != self.owner['pid'] or not is_fresh(st):
            raise RuntimeError(f'控制器状态过期或 PID 不一致: {st.get("pid")} vs {self.owner["pid"]}')
        if (not st['healthy']) or st['fault_latched'] or (not all(st['enabled'])):
            raise RuntimeError(f'硬件/CAN 保护已触发，立即停止任务: state={st["state"]} reason={st["reason"]} enabled={st["enabled"]}')
        return st

    def write_lease(self, payload):
        body = {'session_id': self.session, 'lease_monotonic_s': time.monotonic()}
        body.update(payload)
        write_json(self.request_path, body)

    def pause_and_resume_hold(self, why):
        """在线平滑冻结当前移动并恢复 HOLD_READY（不掉力、无跳变）。"""
        print(f'    [即时中止] {why} -> 冻结当前轨迹并切回安全保持', flush=True)
        t0 = time.monotonic()
        while time.monotonic() - t0 < 2.5:
            self.write_lease({'seq': self.cur_seq, 'pause': True})
            time.sleep(0.05)
            st = self.check_health()
            if st['state'] == 'PAUSED_HOLD' and max_joint_diff(st['last_joint_deg'], st['reference_joint_deg']) <= 0.9:
                break
        time.sleep(0.25)
        t1 = time.monotonic()
        while time.monotonic() - t1 < 3.0:
            self.write_lease({'seq': self.cur_seq, 'pause': False, 'resume_from_pause': True})
            time.sleep(0.05)
            st = self.check_health()
            if st['state'] == 'HOLD_READY':
                return st
        raise RuntimeError('暂停后恢复 HOLD_READY 超时')

    def resume_if_safe_pause(self, st):
        """若人为触碰引起轻微跟踪误差暂停（非硬件故障），待松手回稳后自动恢复保持。"""
        if st['reason'] not in ('tracking_error_3p5deg', 'lease_expired_or_pause', 'not_settled_before_move'):
            raise RuntimeError(f'控制器处于不可自动恢复的暂停原因: {st["reason"]}')
        print(f'    [外力暂停检测] 检测到 {st["reason"]}，等待回稳后自动恢复...', flush=True)
        t0 = time.monotonic()
        settled_since = None
        while time.monotonic() - t0 < 10.0:
            self.write_lease({'seq': self.cur_seq, 'pause': True})
            time.sleep(0.06)
            st = self.check_health()
            err = max_joint_diff(st['last_joint_deg'], st['reference_joint_deg'])
            if err <= 0.85:
                if settled_since is None:
                    settled_since = time.monotonic()
                if time.monotonic() - settled_since >= 0.35:
                    break
            else:
                settled_since = None
        t1 = time.monotonic()
        while time.monotonic() - t1 < 3.0:
            self.write_lease({'seq': self.cur_seq, 'pause': False, 'resume_from_pause': True})
            time.sleep(0.05)
            st = self.check_health()
            if st['state'] == 'HOLD_READY':
                print('    [外力暂停恢复] 机械臂已回稳并恢复 HOLD_READY', flush=True)
                return st
        raise RuntimeError('外力暂停后恢复失败')

    def move_to(self, target_q, speed_deg_s, goal_name, monitor_hold=False):
        """平滑移动到目标关节角。若 monitor_hold=True，20Hz 实时监测滑落并即时中止。"""
        cur_ref = self.check_health()['reference_joint_deg']
        if max_joint_diff(target_q, cur_ref) > 68.0:
            mid = [round(0.5 * (a + b), 3) for a, b in zip(cur_ref, target_q)]
            st_m, ok_m, info_m = self.move_to(mid, speed_deg_s, f'{goal_name}_p1', monitor_hold=monitor_hold)
            if not ok_m:
                return st_m, False, info_m
            return self.move_to(target_q, speed_deg_s, f'{goal_name}_p2', monitor_hold=monitor_hold)

        self.cur_seq += 1
        seq = self.cur_seq
        t0 = time.monotonic()
        slip_count = 0
        while True:
            self.write_lease({
                'seq': seq,
                'kind': 'move',
                'target_joint_deg': target_q,
                'speed_deg_s': speed_deg_s,
                'goal': goal_name,
            })
            time.sleep(0.05)
            st = self.check_health()
            if st['state'] == 'PAUSED_HOLD':
                st = self.resume_if_safe_pause(st)
                if monitor_hold:
                    g_now = float((st.get('gripper') or {}).get('opening_mm', 0.0))
                    if g_now < HOLD_MIN_MM or g_now > HOLD_MAX_MM:
                        return st, False, {'reason': 'slip_with_contact_pause', 'opening_mm': g_now, 'goal': goal_name}
                # 非持物阶段遇到外力暂停，恢复后重发当前移动
                self.cur_seq += 1
                seq = self.cur_seq
                t0 = time.monotonic()
                continue

            if monitor_hold:
                g_mm = float((st.get('gripper') or {}).get('opening_mm', 0.0))
                if g_mm < HOLD_MIN_MM or g_mm > HOLD_MAX_MM:
                    slip_count += 1
                else:
                    slip_count = 0
                if slip_count >= SLIP_DEBOUNCE_COUNT:
                    st_stop = self.pause_and_resume_hold(
                        f'搬运阶段检测到夹爪行程异常 ({g_mm:.2f} mm, 目标={goal_name})'
                    )
                    return st_stop, False, {'reason': 'slip_during_transport', 'opening_mm': g_mm, 'goal': goal_name}

            if (
                st['seq'] == seq
                and st['state'] == 'HOLD_READY'
                and max_joint_diff(st['reference_joint_deg'], target_q) < 0.05
                and max_joint_diff(st['last_joint_deg'], target_q) < 0.85
            ):
                return st, True, None
            if time.monotonic() - t0 > 35.0:
                raise RuntimeError(f'移动超时 {goal_name}: state={st["state"]} reason={st["reason"]}')

    def grip(self, stroke_mm, effort_mnm=600, dur_s=1.8, goal_name='grip'):
        self.cur_seq += 1
        seq = self.cur_seq
        t0 = time.monotonic()
        while time.monotonic() - t0 < dur_s:
            self.write_lease({
                'seq': seq,
                'kind': 'gripper',
                'stroke_mm': stroke_mm,
                'effort_mnm': effort_mnm,
                'enable_flag': 1,
                'duration_s': dur_s,
                'goal': goal_name,
            })
            time.sleep(0.08)
            st = self.check_health()
            if st['state'] == 'PAUSED_HOLD':
                self.resume_if_safe_pause(st)
        time.sleep(0.18)
        return self.check_health()

    def snap_and_detect(self, tag, run_3d=True):
        cmd = [
            sys.executable,
            str(TRIAL / 'gemini2_snap.py'),
            str(self.out_dir),
            tag,
        ]
        if not run_3d:
            cmd.append('--rgb-only')
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=45)
        if p.returncode != 0:
            raise RuntimeError(f'相机抓拍失败 ({tag}): {p.stdout} {p.stderr}')
        snap = read_json(self.out_dir / f'{tag}_summary.json')
        det = None
        if run_3d:
            det = detect_scene_objects(
                self.out_dir / f'{tag}_raw.jpg',
                self.out_dir / f'{tag}_depth.npz',
                snap['q_deg'],
                self.out_dir / f'{tag}_detected.jpg',
            )
            write_json(self.out_dir / f'{tag}_detected.json', det)
        return snap, det


def main():
    ap = argparse.ArgumentParser(description='PiPER 真机纯净 80° 接近竖直抓取与实时人为干扰纠错程序')
    ap.add_argument('--max-attempts', type=int, default=15, help='最大抓取/纠错循环次数')
    ap.add_argument('--wait-if-on-blue-start', action='store_true', default=True,
                    help='启动时若小黄鸭已在蓝色小台子上，则悬停巡检位等待人工放回白桌面后再开抓')
    ap.add_argument('--no-wait-if-on-blue-start', dest='wait_if_on_blue_start', action='store_false')
    ap.add_argument('--dry-check-ik', action='store_true', help='仅做离线 80° 竖直抓姿 IK 校验，不驱动真机')
    args = ap.parse_args()

    if args.dry_check_ik:
        print('=== 离线校验 80° 接近竖直抓姿 IK 覆盖 ===', flush=True)
        for name, xy, yaw, zs in [
            ('白桌中部', [0.35, 0.08], 0.0, [Z_HOVER, Z_GRASP_TABLE, Z_GRASP_TABLE + LIFT_DELTA_Z]),
            ('白桌近处', [0.27, 0.08], 0.0, [Z_HOVER, Z_GRASP_TABLE, Z_GRASP_TABLE + LIFT_DELTA_Z]),
            ('白桌远处', [0.42, 0.08], 0.0, [Z_HOVER, Z_GRASP_TABLE, Z_GRASP_TABLE + LIFT_DELTA_Z]),
            ('蓝台贴边-90°', [0.32, 0.03], -90.0, [Z_HOVER, Z_GRASP_TABLE, Z_GRASP_TABLE + LIFT_DELTA_Z]),
            ('蓝台中心放置', [0.35, -0.06], 0.0, [Z_HOVER, 0.030]),
        ]:
            qs, tilt = solve_vertical_sequence(xy, zs, yaw_deg=yaw)
            print(f'  [PASS] {name:10s}: 与桌面夹角={90.0 - tilt:.1f}° (tilt={tilt:.1f}°), q_grasp={qs[1]}', flush=True)
        return

    run_id = datetime.datetime.now().strftime('run_%Y%m%d_%H%M%S')
    out_dir = TRIAL / 'live_recovery_runs' / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / 'live_recovery_report.json'

    # 读取已有蓝色台子标定参考作为初始兜底，巡检时如清晰看到蓝台则动态刷新
    fallback_survey = TRIAL / 'blue_platform_trials' / 'survey_wide_detected.json'
    blue_ref = read_json(fallback_survey)['blue_platform'] if fallback_survey.exists() else None

    bot = LiveRobotController(out_dir)
    events = []

    def log_event(ev_type, msg, details=None):
        entry = {
            'time': datetime.datetime.now().strftime('%H:%M:%S.%f')[:-3],
            'event': ev_type,
            'message': msg,
            'details': details or {},
        }
        events.append(entry)
        print(f'[{entry["time"]}] [{ev_type}] {msg}', flush=True)
        write_json(report_path, {
            'run_id': run_id,
            'out_dir': str(out_dir),
            'status': 'RUNNING',
            'events': events,
        })

    def update_blue_ref(det):
        nonlocal blue_ref
        bp = det.get('blue_platform') if isinstance(det, dict) else None
        if bp and 'center_xy_m' in bp and bp.get('pixel_count', 0) >= 8000:
            blue_ref = bp

    def get_blue_place_target():
        assert blue_ref is not None, '未检测到蓝色小台子参考'
        cx = round(float(blue_ref['center_xy_m'][0]) - 0.008, 4)
        cy = round(float(blue_ref['center_xy_m'][1]), 4)
        z_place = round(float(blue_ref['median_m'][2]) + 0.016, 4)
        return [cx, cy], z_place

    def wait_for_visible_duck(tag_prefix, max_polls=35):
        for poll in range(max_polls):
            _, det = bot.snap_and_detect(f'{tag_prefix}_scan{poll}', run_3d=True)
            update_blue_ref(det)
            duck = det.get('duck')
            if duck and 'center_xy_m' in duck:
                return det, duck
            if poll == 0 or poll % 4 == 0:
                log_event('WAITING_FOR_DUCK', '视野内暂未看到小黄鸭，请将其放到桌面视野中，持续监测中...')
            time.sleep(1.2)
        raise RuntimeError('连续等待超时，视野中始终未检测到小黄鸭')

    log_event('SESSION_START', f'纯净正常抓取与实时纠错启动（默认 80° 接近竖直抓姿），目录={run_id}')

    # 先张爪并平滑升至全局巡检位
    bot.grip(65.0, 500, 1.3, 'init_open')
    bot.move_to(Q_SURVEY, 15.0, 'init_survey', monitor_hold=False)

    # 启动首检：若鸭子还在蓝色台子上，则悬停等待用户放到白桌面再开始
    if args.wait_if_on_blue_start:
        for w_idx in range(45):
            det0, duck0 = wait_for_visible_duck(f'start_w{w_idx}')
            on_b0, b_info0 = is_on_blue_platform(duck0, blue_ref)
            if not on_b0:
                log_event('START_TARGET_READY', f'检测到小黄鸭位于台外桌面 {b_info0["duck_xy"]}，开始正常抓取！', b_info0)
                break
            if w_idx == 0 or w_idx % 5 == 0:
                log_event('WAIT_OFF_BLUE', f'小黄鸭目前仍在蓝色小台子上 {b_info0["duck_xy"]}，请放到台外白桌面后自动开始抓取...', b_info0)
            time.sleep(1.2)

    completed = False
    completed_info = None
    attempts_done = 0

    for attempt in range(1, args.max_attempts + 1):
        attempts_done = attempt
        log_event('ATTEMPT_START', f'=== 第 {attempt} 轮：巡检定位并准备以接近竖直角度(>60°)抓取 ===')

        # 1. 确保张爪并在巡检位定位小黄鸭
        bot.grip(65.0, 500, 1.2, f'a{attempt}_open')
        bot.move_to(Q_SURVEY, 15.0, f'a{attempt}_survey', monitor_hold=False)
        det_loc, duck_loc = wait_for_visible_duck(f'a{attempt}_loc')
        on_b_now, b_now = is_on_blue_platform(duck_loc, blue_ref)
        if on_b_now and attempt > 1:
            # 经过至少一轮后，在巡检位复核已在蓝色台子上
            time.sleep(1.5)
            _, det_re = bot.snap_and_detect(f'a{attempt}_reverify_on_blue', run_3d=True)
            update_blue_ref(det_re)
            on_b2, b_info2 = is_on_blue_platform(det_re.get('duck'), blue_ref)
            if on_b2:
                log_event('TASK_COMPLETE_ON_BLUE_PLATFORM', f'二次复核确认小黄鸭已稳稳在蓝色小台子上 {b_info2["duck_xy"]}！', b_info2)
                completed = True
                completed_info = b_info2
                break

        dxy = [round(float(duck_loc['center_xy_m'][0]), 4), round(float(duck_loc['center_xy_m'][1]), 4)]
        if not is_in_desk_bounds(dxy):
            log_event('TARGET_OUT_OF_REACH', f'小黄鸭位置 {dxy} 超出安全工作范围，请移回桌面中央区域，1.5s 后重试...', {'duck_xy': dxy})
            time.sleep(1.5)
            continue

        # 2. 规划接近竖直（优先 80°）的抓取序列，贴近蓝台边缘自动 -90° 平行避障
        yaw_deg = choose_grasp_yaw(dxy, blue_ref)
        if yaw_deg != 0.0:
            log_event('EDGE_AVOID_YAW', f'目标紧邻蓝色台子边缘 (y={dxy[1]:.4f}m)，自动切换 -90° 平行避障抓姿')

        try:
            (q_pre, q_grp, q_lft), used_tilt = solve_vertical_sequence(
                dxy, [Z_HOVER, Z_GRASP_TABLE, Z_GRASP_TABLE + LIFT_DELTA_Z], yaw_deg=yaw_deg
            )
        except Exception as e:
            log_event('IK_RETRY', f'当前位置 {dxy} 求解竖直抓姿失败 ({e})，1.5s 后重新扫描')
            time.sleep(1.5)
            continue

        horiz_angle = round(90.0 - used_tilt, 1)
        log_event(
            'GRASP_APPROACH',
            f'目标 {dxy}，以与桌面 {horiz_angle}°（接近竖直, yaw={yaw_deg:.0f}°）下探抓取',
            {'duck_xy': dxy, 'horiz_angle_deg': horiz_angle, 'tilt_deg': used_tilt, 'yaw_deg': yaw_deg},
        )

        # 3. 悬停 -> 接近竖直下探 -> 正常合爪
        bot.move_to(q_pre, 15.0, f'a{attempt}_pre', monitor_hold=False)
        bot.move_to(q_grp, 9.5,  f'a{attempt}_descend', monitor_hold=False)
        st_c = bot.grip(0.0, 620, 2.0, f'a{attempt}_close')
        g_pre = float(st_c['gripper']['opening_mm'])

        # 第一层空抓检测：合爪行程直接判空
        if g_pre < HOLD_MIN_MM or g_pre > HOLD_MAX_MM:
            log_event(
                'EMPTY_GRASP_CONFIRMED',
                f'合爪行程检测为空抓/未夹住 (opening={g_pre:.2f} mm，正常范围 {HOLD_MIN_MM}-{HOLD_MAX_MM} mm) -> 立即张爪退回重抓！',
                {'grip_pre_mm': g_pre, 'stage': 'post_close_stroke'},
            )
            bot.grip(65.0, 500, 1.3, f'a{attempt}_empty_open')
            bot.move_to(q_pre, 14.0, f'a{attempt}_empty_retreat', monitor_hold=False)
            continue

        # 4. 试提前近距 RGB -> 试提 +65mm -> 试提后近距 RGB + 行程双重核验
        snap_pre, _ = bot.snap_and_detect(f'a{attempt}_prelift', run_3d=False)
        st_l, lift_ok, lift_slip = bot.move_to(q_lft, 9.5, f'a{attempt}_lift', monitor_hold=True)
        if not lift_ok:
            log_event(
                'SLIP_DURING_LIFT_DETECTED',
                f'试提阶段检测到滑落/失持 ({lift_slip}) -> 立即张爪返回巡检位重新扫描！',
                lift_slip,
            )
            bot.grip(65.0, 500, 1.3, f'a{attempt}_liftslip_open')
            bot.move_to(Q_SURVEY, 14.0, f'a{attempt}_liftslip_survey', monitor_hold=False)
            continue

        g_post = float(st_l['gripper']['opening_mm'])
        snap_post, _ = bot.snap_and_detect(f'a{attempt}_postlift', run_3d=False)
        lift_eval = evaluate_lift(snap_pre, snap_post, g_pre, g_post)
        if not lift_eval['held']:
            ev_name = 'SLIP_DURING_LIFT_DETECTED' if (g_pre >= HOLD_MIN_MM and g_post < HOLD_MIN_MM) else 'EMPTY_GRASP_CONFIRMED'
            log_event(
                ev_name,
                f'试提核验未稳固持有 (grip {g_pre:.1f}->{g_post:.1f}mm, uv_shift={lift_eval["uv_shift_px"]}px, ratio={lift_eval["pixel_ratio"]}) -> 自动张爪重抓！',
                lift_eval,
            )
            bot.grip(65.0, 500, 1.3, f'a{attempt}_badlift_open')
            bot.move_to(q_pre, 14.0, f'a{attempt}_badlift_retreat', monitor_hold=False)
            continue

        log_event(
            'HOLDING_CONFIRMED',
            f'试提核验通过，稳固持有小黄鸭 (grip {g_pre:.1f}->{g_post:.1f}mm, uv_shift={lift_eval["uv_shift_px"]}px, ratio={lift_eval["pixel_ratio"]})',
            lift_eval,
        )

        # 5. 全程 20Hz 持物监控搬运：先升至安全搬运高度 -> 水平移至蓝色台子正上方
        place_xy, z_place_blue = get_blue_place_target()
        (q_plc_pre, q_plc), plc_tilt = solve_vertical_sequence(place_xy, [Z_HOVER, z_place_blue], yaw_deg=0.0)

        st_up, ok_up, slip_up = bot.move_to(q_pre, 13.0, f'a{attempt}_raise_hover', monitor_hold=True)
        if not ok_up:
            log_event('SLIP_DROP_DETECTED_DURING_TRANSPORT', f'抬升途中检测到滑落 ({slip_up}) -> 立即中止并返回巡检位重找！', slip_up)
            bot.grip(65.0, 500, 1.3, f'a{attempt}_slipup_open')
            bot.move_to(Q_SURVEY, 14.0, f'a{attempt}_slipup_survey', monitor_hold=False)
            continue

        st_tr, ok_tr, slip_tr = bot.move_to(q_plc_pre, 13.0, f'a{attempt}_transit_to_blue', monitor_hold=True)
        if not ok_tr:
            log_event('SLIP_DROP_DETECTED_DURING_TRANSPORT', f'水平搬运途中检测到滑落 ({slip_tr}) -> 立即中止并返回巡检位重找！', slip_tr)
            bot.grip(65.0, 500, 1.3, f'a{attempt}_sliptr_open')
            bot.move_to(Q_SURVEY, 14.0, f'a{attempt}_sliptr_survey', monitor_hold=False)
            continue

        # 6. 下降放置前再做一次行程 + 腕部 RGB 视觉复核
        g_preplace = float(st_tr['gripper']['opening_mm'])
        snap_preplace, _ = bot.snap_and_detect(f'a{attempt}_preplace', run_3d=False)
        px_preplace = int((snap_preplace.get('rgb_2d_duck') or {}).get('pixel_count', 0))
        if not (HOLD_MIN_MM <= g_preplace <= HOLD_MAX_MM and px_preplace >= 400):
            log_event(
                'SLIP_DROP_DETECTED_PRE_PLACE',
                f'放置前视觉/行程复核未见持物 (opening={g_preplace:.2f}mm, px={px_preplace}) -> 取消放置并回巡检位重找！',
                {'opening_mm': g_preplace, 'px_preplace': px_preplace},
            )
            bot.grip(65.0, 500, 1.3, f'a{attempt}_slippre_open')
            bot.move_to(Q_SURVEY, 14.0, f'a{attempt}_slippre_survey', monitor_hold=False)
            continue

        # 7. 监控下降放置到蓝色小台子中央（约 80° 竖直轻放）
        st_lo, ok_lo, slip_lo = bot.move_to(q_plc, 9.5, f'a{attempt}_lower_to_blue', monitor_hold=True)
        if not ok_lo:
            log_event('SLIP_DROP_DETECTED_DURING_TRANSPORT', f'下降放置途中检测到滑落 ({slip_lo}) -> 立即中止并返回巡检位重找！', slip_lo)
            bot.grip(65.0, 500, 1.3, f'a{attempt}_sliplo_open')
            bot.move_to(q_plc_pre, 14.0, f'a{attempt}_sliplo_retreat', monitor_hold=False)
            bot.move_to(Q_SURVEY, 14.0, f'a{attempt}_sliplo_survey', monitor_hold=False)
            continue

        bot.grip(65.0, 500, 1.5, f'a{attempt}_release')
        log_event('PLACED_ON_BLUE_ATTEMPT', f'已在蓝色台子目标位置 {place_xy}（桌面夹角 {90.0 - plc_tilt:.1f}°）释放，退回巡检位验收...')
        bot.move_to(q_plc_pre, 14.0, f'a{attempt}_post_place_up', monitor_hold=False)
        bot.move_to(Q_SURVEY, 15.0, f'a{attempt}_post_place_survey', monitor_hold=False)

        # 8. 放错位置验收（等待 1.0s 稳定并给人为挪偏留出窗口 -> 初检 -> 若在蓝台上再等 1.5s 二次防抖复核）
        time.sleep(1.0)
        det_v1, duck_v1 = wait_for_visible_duck(f'a{attempt}_verify1')
        on_b1, info_v1 = is_on_blue_platform(duck_v1, blue_ref)
        if not on_b1:
            log_event(
                'MISPLACEMENT_CONFIRMED_FROM_WRIST_RGBD',
                f'验收发现小黄鸭偏离蓝色小台子 {info_v1["duck_xy"]} (in_3d={info_v1["in_3d"]}, in_2d={info_v1["in_2d"]}) -> 立即启动纠偏重抓！',
                info_v1,
            )
            continue

        # 二次防抖复核（1.5s 后再次确认未被挪偏）
        log_event('PLACEMENT_PRELIMINARY_OK', f'首次验收小黄鸭在蓝色小台子上 {info_v1["duck_xy"]}，1.5s 后执行最终确认...')
        time.sleep(1.5)
        det_v2, duck_v2 = wait_for_visible_duck(f'a{attempt}_verify2')
        on_b2, info_v2 = is_on_blue_platform(duck_v2, blue_ref)
        if not on_b2:
            log_event(
                'MISPLACEMENT_CONFIRMED_FROM_WRIST_RGBD',
                f'二次复核检测到小黄鸭已被移出蓝色小台子 {info_v2["duck_xy"]} -> 立即启动纠偏重抓！',
                info_v2,
            )
            continue

        log_event('TASK_COMPLETE_ON_BLUE_PLATFORM', f'最终验收通过！小黄鸭稳稳位于蓝色小台子 {info_v2["duck_xy"]}！', info_v2)
        completed = True
        completed_info = info_v2
        break

    # 平稳归位至低位停靠保持（绝不断力）
    log_event('RETURNING_PARK', '平滑归位至低位停靠保持位...')
    bot.grip(65.0, 500, 1.0, 'final_open')
    st_final, _, _ = bot.move_to(Q_PARK, 14.0, 'final_return_park', monitor_hold=False)

    final_report = {
        'run_id': run_id,
        'out_dir': str(out_dir),
        'passed': bool(completed),
        'attempts_done': attempts_done,
        'completed_info': completed_info,
        'events': events,
        'final_state': {
            'state': st_final['state'],
            'seq': st_final['seq'],
            'last_joint_deg': st_final['last_joint_deg'],
            'reference_joint_deg': st_final['reference_joint_deg'],
            'enabled': st_final['enabled'],
            'gripper': st_final['gripper'],
            'fault_latched': st_final['fault_latched'],
        },
    }
    write_json(report_path, final_report)
    print(f'\n=== 任务结束: passed={completed}, attempts={attempts_done}, report={report_path} ===', flush=True)


if __name__ == '__main__':
    main()
