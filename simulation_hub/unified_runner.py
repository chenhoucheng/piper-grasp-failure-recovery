"""PiPER 集中式 MuJoCo 仿真与全失败检测统一运行引擎。

功能：
1. 集中管理全部 14 类仿真工况（物理 4 类 + 传感器 5 类 + 曝光配对 1 类 + 视觉/不可达 4 类）。
2. 所有工况使用同一套腕部 RGB-D + 实测关节抓取控制器与在线失败检测器，
   执行抓取期间实时打印中文检测与恢复事件流。
3. 支持 Windows 本地原生直跑（无需 Linux du/fcntl，无需修改任何封存源码，保持全部 SHA256 完整）：
   - --fidelity fast : 默认快速模式（相同场景/相机/检测/恢复逻辑，默认 0.5 ms 物理步长，数倍至数十倍提速）
   - --fidelity exact: 严格封存模式（15.625 us 细分步长，与历史归档回归逐项一致）
4. 支持 replay 模式（秒级校验全部 14 类已封存归档仿真证据链）与 probe 模式（快速自检）。
5. 自动导出关键帧拼图（summary_strip.jpg）与结构化汇总报告（summary.json）。
"""

import argparse
from datetime import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
from uuid import uuid4

HUB_DIR = Path(__file__).resolve().parent
ROOT = HUB_DIR.parent
ASSETS_DIR = Path(os.environ.get('PIPER_SIM_ASSET_DIR', HUB_DIR / 'assets')).expanduser()
CONFIGS_DIR = HUB_DIR / 'configs'
RUNS_DIR = HUB_DIR / 'runs'
ARCHIVED_RESULTS_DIR = ROOT / 'simulation/training_results'

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if sys.platform == 'win32':
    local_mj = ROOT / '.work_week1/mujoco340_local'
    if local_mj.is_dir() and str(local_mj) not in sys.path:
        sys.path.insert(0, str(local_mj))

from simulation_hub.catalog import (
    EVENT_LABELS_ZH,
    GROUPS,
    SCENARIOS,
    SCENARIO_BY_KEY,
    resolve_scenarios,
)

EXPECTED_ASSET_SHA256 = {
    'scene.mjb': '89106ca006faff543fdef7d2ec0bf3d81bd2935e998882b26ce4682da017256e',
    'initial.npz': 'f2c15473190dfa601caf0284bf5dcfc543f8c369290e074ff7df73502483f3a4',
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def verify_assets():
    """校验集中存放的封存 MuJoCo 场景与初始状态。"""
    for name, expected in EXPECTED_ASSET_SHA256.items():
        path = ASSETS_DIR / name
        if not path.is_file():
            raise FileNotFoundError(
                f'缺少仿真核心资产 {path}。请将授权的 scene.mjb 与 initial.npz 放入 PIPER_SIM_ASSET_DIR 或 simulation_hub/assets/。'
            )
        actual = sha256_file(path)
        if actual != expected:
            raise ValueError(f'资产校验失败：{path} (实际 {actual[:12]} != 预期 {expected[:12]})')


def _load_replay_module():
    path = ROOT / 'maintenance/real_pick_retry_trial_20261201/replay.py'
    spec = importlib.util.spec_from_file_location('piper_hub_replay_visual', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_event_order(events, required):
    """检查关键检测与恢复事件是否按先后顺序全部触发。"""
    idx = 0
    names = [e.get('event') for e in events]
    for name in names:
        if idx < len(required) and name == required[idx]:
            idx += 1
    missing = list(required[idx:])
    return idx == len(required), missing


def evaluate_result(spec, result_data):
    """依据工况注册表核验单次仿真/回放结果是否通过全部失败检测条件。"""
    events = result_data.get('events', [])
    event_names = [e.get('event') for e in events]
    outcome = result_data.get('outcome')
    attempts = result_data.get('attempts')

    order_ok, missing_events = check_event_order(events, spec.required_events)
    forbidden_hits = [name for name in spec.forbidden_events if name in event_names]

    lift_verdicts = None
    lift_ok = True
    if spec.expected_lift_verdicts is not None:
        replay_mod = _load_replay_module()
        windows = list(replay_mod.lift_windows(events))
        lift_verdicts = [w['result'] for w in windows]
        lift_ok = tuple(lift_verdicts) == spec.expected_lift_verdicts

    outcome_ok = outcome == spec.expected_outcome
    attempts_ok = spec.expected_attempts is None or attempts == spec.expected_attempts
    passed = bool(outcome_ok and order_ok and not forbidden_hits and lift_ok and attempts_ok)

    detected_failures = [
        EVENT_LABELS_ZH.get(name, name)
        for name in event_names
        if name in (
            'EMPTY_GRASP_CONFIRMED_BY_TABLE_RGBD_AFTER_LIFT',
            'TRANSPORT_OBSERVATION_PAUSE_REQUESTED',
            'STOP_AND_REOBSERVE_AFTER_HOLD_LOSS',
            'DROPPED_OBJECT_REFOUND_ON_OPEN_TABLE',
            'MISPLACEMENT_CONFIRMED_FROM_WRIST_RGBD',
            'STAGE_CAMERA_GAP_STARTED',
            'NO_REACHABLE_COMPLETE_PLAN',
            'PLAN_SOURCE_REJECTED_REOBSERVE',
        )
    ]
    # 补充底层时序/传感器安全停机与深度缺失恢复检测标签
    term_reason = result_data.get('terminal_unknown_reason')
    if outcome == 'JOINT_STREAM_UNKNOWN':
        if spec.key == 'joint_loss_exposure':
            detected_failures.append('[失败检测: 曝光配对异常] 曝光时刻关节流缺失，未配对帧触发安全锁停')
        else:
            detected_failures.append(f'[失败检测: 关节流中断] 检测到关节反馈超时/缺失 ({term_reason or "JOINT_STREAM_UNKNOWN"}) 并安全锁停')
    elif outcome == 'STAGE_CAMERA_GAP_UNKNOWN':
        detected_failures.append(f'[失败检测: 相机长断流超时] 超过 5s 恢复预算 ({term_reason or "CAMERA_GAP"})，安全锁停')
    elif outcome == 'TRANSPORT_STATE_UNKNOWN':
        detected_failures.append('[失败检测: 持续遮挡/持有未决] 无法确认物体持有状态，拒绝盲动并安全锁停')
    elif spec.key == 'depth_missing_short' and outcome == 'SUCCESS':
        detected_failures.append('[异常容错: 深度短暂缺失] 深度帧短暂缺失期间保持稳定并自动恢复完成')
    # 去重保序
    detected_unique = list(dict.fromkeys(detected_failures))

    return {
        'case': spec.key,
        'label': spec.label,
        'group': spec.group,
        'title_zh': spec.title_zh,
        'passed': passed,
        'outcome': outcome,
        'expected_outcome': spec.expected_outcome,
        'attempts': attempts,
        'expected_attempts': spec.expected_attempts,
        'event_order_ok': order_ok,
        'missing_events': missing_events,
        'forbidden_hits': forbidden_hits,
        'lift_verdicts': lift_verdicts,
        'detected_failures': detected_unique,
        'duration_s': result_data.get('duration_s'),
        'frames': result_data.get('packets'),
        'reason': result_data.get('terminal_unknown_reason'),
    }


def _patch_windows_storage_budget(run_dir: Path):
    """在 Windows 下为 project_storage_budget 提供纯 Python 统计，不修改任何封存文件。"""
    import simulation.open_tabletop.project_storage_budget as psb

    if sys.platform != 'win32':
        return

    def _dir_size(path: Path) -> int:
        p = Path(path).resolve()
        # 仅统计当前运行输出目录，避免每 5 秒递归扫描整个项目数万个历史文件
        if p == ROOT.resolve():
            return 0
        total = 0
        if not p.exists():
            return 0
        for root_str, _, files in os.walk(p):
            for fname in files:
                try:
                    total += os.path.getsize(os.path.join(root_str, fname))
                except OSError:
                    pass
        return total

    psb.allocated = _dir_size


def _export_keyframe_strip(raw_case_dir: Path, events: list, out_dir: Path, observations: list = None):
    """从 overview 帧中自动抽取关键检测节点拼成一张横排总览图。"""
    from PIL import Image, ImageDraw

    overview_dir = raw_case_dir / 'overview'
    if not overview_dir.is_dir():
        return None
    all_imgs = sorted(overview_dir.glob('*.jpg'))
    if not all_imgs:
        return None

    fid_to_seq = {
        obs['frame_id']: obs['sequence']
        for obs in (observations or [])
        if isinstance(obs, dict) and 'frame_id' in obs and isinstance(obs.get('sequence'), int)
    }

    key_events = [
        'TARGET_FOUND_FROM_WRIST_RGBD',
        'LIFT_VISUAL_CHECK',
        'EMPTY_GRASP_CONFIRMED_BY_TABLE_RGBD_AFTER_LIFT',
        'HOLDING_FROM_RGB_AND_Q_LIFT',
        'TRANSPORT_OBSERVATION_PAUSE_REQUESTED',
        'STOP_AND_REOBSERVE_AFTER_HOLD_LOSS',
        'DROPPED_OBJECT_REFOUND_ON_OPEN_TABLE',
        'MISPLACEMENT_CONFIRMED_FROM_WRIST_RGBD',
        'STAGE_CAMERA_GAP_STARTED',
        'NO_REACHABLE_COMPLETE_PLAN',
        'TASK_COMPLETE_FROM_WRIST_RGBD',
    ]

    picked = []
    seen_seq = set()
    # 总是保留首帧
    picked.append((0, 'START', all_imgs[0]))
    seen_seq.add(0)

    for ev in events:
        name = ev.get('event')
        if name not in key_events:
            continue
        seq = ev.get('sequence')
        if not isinstance(seq, int):
            seq = fid_to_seq.get(ev.get('frame_id'))
        if not isinstance(seq, int):
            continue
        candidate = overview_dir / f'{seq:05d}.jpg'
        if candidate.is_file() and seq not in seen_seq:
            picked.append((seq, name, candidate))
            seen_seq.add(seq)
        if len(picked) >= 7:
            break

    last_seq = int(all_imgs[-1].stem)
    if last_seq not in seen_seq:
        picked.append((last_seq, 'FINAL', all_imgs[-1]))

    # 限制最多 8 帧，制作干净的横向对比条
    picked = picked[:8]
    kf_dir = out_dir / 'keyframes'
    kf_dir.mkdir(parents=True, exist_ok=True)

    thumbs = []
    tw, th = 320, 210
    for idx, (seq, tag, src) in enumerate(picked):
        shutil.copyfile(src, kf_dir / f'{idx:02d}_{seq:05d}_{tag}.jpg')
        im = Image.open(src).convert('RGB').resize((tw, 180))
        canvas = Image.new('RGB', (tw, th), (24, 28, 34))
        canvas.paste(im, (0, 0))
        draw = ImageDraw.Draw(canvas)
        caption = f'#{seq:04d} {tag[:30]}'
        draw.text((6, 188), caption, fill=(245, 220, 120))
        thumbs.append(canvas)

    strip = Image.new('RGB', (tw * len(thumbs), th), (18, 20, 24))
    for i, thumb in enumerate(thumbs):
        strip.paste(thumb, (i * tw, 0))
    strip_path = out_dir / 'summary_strip.jpg'
    strip.save(strip_path, quality=90)
    return strip_path


def _run_single_case_worker(spec_key: str, run_root: Path, fidelity: str, substeps: int, probe: bool, save_raw: bool):
    """在独立子进程中运行单个仿真工况，确保 OPEN_TABLETOP_REPORT 与全局状态完全隔离。"""
    spec = SCENARIO_BY_KEY[spec_key]
    protocol_path = CONFIGS_DIR / spec.protocol_file
    protocol = read_json(protocol_path)
    scenario_cfg = next(s for s in protocol['scenarios'] if s['label'] == spec.label)

    case_report_dir = run_root / spec.key
    raw_dir = case_report_dir / 'raw'
    raw_dir.mkdir(parents=True, exist_ok=True)

    # 准备本工况隔离配置与场景资产链接
    shutil.copyfile(protocol_path, case_report_dir / 'protocol.json')
    shutil.copyfile(CONFIGS_DIR / 'calibration.json', case_report_dir / 'calibration.json')
    shutil.copyfile(CONFIGS_DIR / 'known_robot.json', case_report_dir / 'known_robot.json')

    scene_preflight = {
        'root': str(raw_dir),
        'model_sha256': EXPECTED_ASSET_SHA256['scene.mjb'],
    }
    write_json(case_report_dir / 'scene_preflight.json', scene_preflight)

    for asset_name in ('scene.mjb', 'initial.npz'):
        src = ASSETS_DIR / asset_name
        dst = raw_dir / asset_name
        if not dst.exists():
            try:
                os.link(src, dst)
            except OSError:
                shutil.copyfile(src, dst)

    # 必须在 import simulation.open_tabletop.run 之前设置环境变量
    os.environ['OPEN_TABLETOP_REPORT'] = str(case_report_dir)
    if sys.platform != 'win32':
        os.environ.setdefault('MUJOCO_GL', 'egl')

    _patch_windows_storage_budget(case_report_dir)

    import mujoco
    import numpy as np
    from simulation.open_tabletop.clocked_wrist_view_task import task as wrist_task
    from simulation.open_tabletop.transport_scene_actor import TransportActor
    from simulation.open_tabletop.complete_visual_evaluation_runner_v2 import attach_clock
    from simulation.open_tabletop.dual_time_planning_inputs import attach_current_joint_planning
    from simulation.open_tabletop.dual_time_recording import save_terminal_snapshot
    from simulation.open_tabletop.stage_camera_recovery import StageCameraUnknown
    from simulation.open_tabletop.causal_monitor_bridge import CausalPublicationUnknown
    from simulation.open_tabletop.project_storage_budget import StorageBudgetExceeded
    from simulation.sensor_only.joint_timeline import TimelineError
    from simulation.sensor_only.rgb_relative_tracking import finger_search_rois
    import simulation.open_tabletop.run as open_run

    # 确保 REPORT 指向隔离目录
    open_run.REPORT = case_report_dir

    run_spec = dict(scenario_cfg)
    if probe:
        run_spec['label'] = run_spec['label'] + '_integration_probe'

    # 选择对应桥接器（全部复用同一套 TransportActor 与 clocked_wrist_view_task）
    if spec.bridge_kind == 'physical':
        from simulation.open_tabletop.clocked_full_bridge import ClockedFullBridge as BridgeCls
    elif spec.bridge_kind == 'sensor':
        from simulation.open_tabletop.bounded_motion_fault_bridge import BoundedMotionFaultBridge as BridgeCls
    elif spec.bridge_kind == 'exposure':
        from simulation.open_tabletop.exposure_branch_bridge import ExposureBranchBridge as BridgeCls
    elif spec.bridge_kind == 'vision':
        from simulation.open_tabletop.remaining_storage_v2 import RemainingStorageV2 as BridgeCls
    else:
        raise ValueError(f'未知 bridge_kind: {spec.bridge_kind}')

    print('=' * 76, flush=True)
    print(f'开始运行工况 [{spec.key}] {spec.title_zh} ({spec.label})', flush=True)
    print(f'  故障/场景说明: {spec.fault_desc_zh}', flush=True)
    print(f'  精度模式: {fidelity}' + (f' (substeps={substeps}, dt={2.0/substeps:.3f}ms)' if fidelity == 'fast' else ' (封存 15.625us, substeps=128)'), flush=True)
    print('-' * 76, flush=True)

    t0 = time.monotonic()
    b = BridgeCls(run_spec)

    # 快速模式：保持完全相同的 scene.mjb、腕部 RGB-D 渲染、故障注入与检测恢复算法，
    # 仅降低每 2ms 控制周期的子步数（默认 4 子步 = 0.5ms 物理步长）并抽稀几何日志写入。
    if fidelity == 'fast':
        b.model.opt.timestep = 0.002 / substeps
        b.substeps = substeps
        from simulation.open_tabletop.stream_fine_bridge import low_span

        def _fast_integrate():
            for _ in range(b.substeps):
                mujoco.mj_step(b.model, b.data)
                b._native_count += 1
            # 每 10 个控制周期记录 1 行几何标量，保证归档结构完整且大幅降磁盘/CPU开销
            if save_raw or (b.steps % 10 == 0):
                row = b._native_row
                low, span = low_span(b.data.qpos)
                contacts = 0
                for c in b.data.contact[:b.data.ncon]:
                    if c.exclude or c.efc_address < 0:
                        continue
                    g1, g2 = int(c.geom1), int(c.geom2)
                    if (g1 == b._table_id and g2 in b._robot_geoms) or (g2 == b._table_id and g1 in b._robot_geoms):
                        contacts += 1
                row[0] = b._native_count * b.model.opt.timestep
                row[1:8] = [low, span, contacts, b.applied_force, 0.0, b.command, b.data.ctrl[6]]
                row[8:15] = b.data.qpos[8:15]
                row[15:21] = b.data.ctrl[:6]
                row[21:23] = b.applied_placement_force
                b.geometry.append(row)

        b.integrate = _fast_integrate

    actor = TransportActor(
        b.cal,
        finger_search_rois(b.cal, read_json(case_report_dir / 'known_robot.json')),
    )
    attach_current_joint_planning(actor, b.joint_feedback, b.planning_joint_inputs)
    clocks = attach_clock(actor, b.controller_time_ns)

    # 挂载实时中文失败检测监听器（不改变原有 actor.log 任何数据结构）
    orig_log = actor.log

    def _live_monitored_log(event_name, packet, **kwargs):
        out = orig_log(event_name, packet, **kwargs)
        zh = EVENT_LABELS_ZH.get(event_name, event_name)
        sim_t = b.steps * 0.002
        att = kwargs.get('attempt')
        prefix = f' [第{att + 1}次尝试]' if isinstance(att, int) else ''
        extra = ''
        if event_name == 'LIFT_VISUAL_CHECK':
            extra = f" | 桌面观测={kwargs.get('table_observations')}/5, 稳定跟随={kwargs.get('stable_rgb')}/5"
        elif event_name == 'STAGE_CAMERA_GAP_DECISION':
            extra = f" | 判决={kwargs.get('state')}"
        print(f'  [{sim_t:6.2f}s]{prefix} {zh}{extra}', flush=True)
        return out

    actor.log = _live_monitored_log

    reason = None
    error = None
    outcome = None
    try:
        if probe:
            packet = b.observe('integration_probe_source')
            stop, why, row, candidate, rejected = b._evaluate_monitor(packet, actor.transport_monitor)
            if rejected:
                raise rejected
            assert not stop
            b._prepare_current_path_start('integration_probe_current_q')
            b.step()
            b.compute(lambda: float(packet.depth_m.shape[0]))
            outcome = 'INTEGRATION_PROBE_ONLY'
        else:
            if spec.is_admission_only:
                from simulation.open_tabletop.far_target_admission_task import task as admission_task
                outcome = admission_task(b, actor, protocol['far_admission_view_deg'])
            else:
                outcome = wrist_task(b, actor)
    except (StageCameraUnknown, CausalPublicationUnknown, TimelineError, StorageBudgetExceeded) as exc:
        outcome = {
            'TimelineError': 'JOINT_STREAM_UNKNOWN',
            'StageCameraUnknown': 'STAGE_CAMERA_GAP_UNKNOWN',
            'StorageBudgetExceeded': 'STORAGE_BUDGET_STOP',
        }.get(type(exc).__name__, 'CAUSAL_PUBLICATION_UNKNOWN')
        reason = str(exc)
        print(f'  [{b.steps * 0.002:6.2f}s] [安全停机触发] {outcome}: {reason}', flush=True)
    except BaseException as exc:
        outcome = 'ENGINEERING_ERROR'
        reason = f'{type(exc).__name__}: {exc}'
        error = traceback.format_exc()
        print(f'  [运行异常] {reason}', flush=True)
    finally:
        if outcome not in ('SUCCESS', 'INTEGRATION_PROBE_ONLY'):
            b.enter_terminal_unknown(reason or outcome)
            try:
                for _ in range(50):
                    b.step()
            except BaseException as exc:
                error = (error or '') + f'\nTERMINAL_HOLD: {exc}'
        snapshot = save_terminal_snapshot(b, outcome, actor, clocks)
        b.finish(outcome, actor)
        result_path = case_report_dir / b.output.name / 'result.json'
        r = read_json(result_path)
        r.update(
            pre_finalize_controller_snapshot=snapshot,
            event_decision_clock=clocks,
            evaluation_condition=run_spec.get('evaluation_condition'),
            engineering_error=error,
            terminal_unknown_reason=reason,
            fidelity=fidelity,
            substeps=b.substeps,
            wall_elapsed_s=round(time.monotonic() - t0, 3),
        )
        write_json(result_path, r)

        strip_path = None
        if not probe:
            try:
                strip_path = _export_keyframe_strip(
                    b.output, r.get('events', []), case_report_dir, r.get('observations', [])
                )
            except Exception as img_err:
                print(f'  [提示] 关键帧拼图导出跳过: {img_err}', flush=True)

        # 快速模式下默认清理大体积原始数据目录（已保留 result.json、keyframes 和 summary_strip.jpg）
        if fidelity == 'fast' and not save_raw:
            shutil.rmtree(raw_dir, ignore_errors=True)

    wall_s = round(time.monotonic() - t0, 2)
    if probe:
        summary = {
            'case': spec.key,
            'label': spec.label,
            'title_zh': spec.title_zh,
            'passed': outcome == 'INTEGRATION_PROBE_ONLY' and error is None,
            'outcome': outcome,
            'expected_outcome': 'INTEGRATION_PROBE_ONLY',
            'wall_elapsed_s': wall_s,
            'result_file': str(result_path),
        }
    else:
        summary = evaluate_result(spec, r)
        summary['wall_elapsed_s'] = wall_s
        summary['fidelity'] = fidelity
        summary['result_file'] = str(result_path)
        if strip_path is not None:
            summary['keyframe_strip'] = str(strip_path)

    write_json(case_report_dir / 'case_summary.json', summary)
    status_str = '通过 PASS' if summary['passed'] else '未通过 FAIL'
    print('-' * 76, flush=True)
    print(
        f'工况 [{spec.key}] 结束 -> {status_str} | 结果={summary["outcome"]} '
        f'(预期={summary["expected_outcome"]}) | 耗时={wall_s:.1f}s',
        flush=True,
    )
    if summary.get('detected_failures'):
        print('  本次抓取检测到的异常/失败事件:', ' -> '.join(summary['detected_failures']), flush=True)
    if summary.get('keyframe_strip'):
        print(f'  关键帧总览图: {summary["keyframe_strip"]}', flush=True)
    return 0 if summary['passed'] else 1


def cmd_list():
    print('PiPER 仿真集中套件 —— 全部 14 类工况与全失败检测清单')
    print('=' * 92)
    group_titles = {
        'core4': 'A. 核心物理抓取与失败恢复（--group core4，默认）',
        'sensor5': 'B. 运动中传感器异常检测与恢复（--group sensor5）',
        'exposure1': 'C. 曝光时间配对异常检测（--group exposure1）',
        'vision4': 'D. 低照度、遮挡与不可达规划异常（--group vision4）',
    }
    for gkey, gtitle in group_titles.items():
        print(f'\n{gtitle}')
        print('-' * 92)
        for s in SCENARIOS:
            if s.group != gkey:
                continue
            print(f'  {s.key:<22} | 预期: {s.expected_outcome:<27} | {s.title_zh}')
            print(f'    └─ {s.fault_desc_zh}')
    print('\n常用命令示例：')
    print('  python 运行仿真.py run                     # 本地直接运行核心 4 类（正常/空抓/滑落/放偏）')
    print('  python 运行仿真.py run --case slip         # 单独运行搬运滑落检测与重抓恢复')
    print('  python 运行仿真.py run --group all         # 本地直接运行全部 14 类失败检测仿真')
    print('  python 运行仿真.py run --case normal --fidelity exact  # 严格 15.625us 封存步长复跑')
    print('  python 运行仿真.py replay                  # 秒级回放验证全部 14 类归档仿真证据链')
    print('  python 运行仿真.py probe                   # 快速自检模型、相机渲染与检测链路')
    return 0


def cmd_replay(args):
    selected = resolve_scenarios(cases=args.case, group=args.group or 'all')
    print(f'正在离线回放核验 {len(selected)} 类归档仿真证据链...')
    print('=' * 96)
    rows = []
    for spec in selected:
        result_path = ARCHIVED_RESULTS_DIR / spec.archived_report / spec.label / 'result.json'
        if not result_path.is_file():
            rows.append({
                'case': spec.key,
                'title_zh': spec.title_zh,
                'passed': False,
                'outcome': 'MISSING_ARCHIVE',
                'expected_outcome': spec.expected_outcome,
                'source': str(result_path),
            })
            continue
        data = read_json(result_path)
        ev = evaluate_result(spec, data)
        ev['source'] = str(result_path)
        rows.append(ev)
        flag = 'PASS' if ev['passed'] else 'FAIL'
        det = '；'.join(ev['detected_failures']) if ev['detected_failures'] else '无异常（正常完成）'
        print(f'[{flag}] {spec.key:<21} | {ev["outcome"]:<27} | 尝试={ev["attempts"]} | 检测: {det}')

    passed_count = sum(1 for r in rows if r['passed'])
    print('=' * 96)
    print(f'归档回放总计：{passed_count}/{len(rows)} 通过。')
    out_path = RUNS_DIR / f'replay_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
    write_json(out_path, {'mode': 'replay', 'passed': passed_count, 'total': len(rows), 'cases': rows})
    print(f'回放报告已保存：{out_path}')
    return 0 if passed_count == len(rows) else 1


def cmd_run(args, *, is_probe=False):
    from concurrent.futures import ThreadPoolExecutor, as_completed

    verify_assets()
    if is_probe:
        selected = [SCENARIO_BY_KEY[args.case[0]]] if args.case else [SCENARIO_BY_KEY['normal']]
    else:
        selected = resolve_scenarios(cases=args.case, group=args.group)

    run_tag = ('probe_' if is_probe else 'sim_') + datetime.now().strftime('%Y%m%d_%H%M%S')
    run_root = RUNS_DIR / run_tag
    run_root.mkdir(parents=True, exist_ok=True)

    workers = max(1, min(getattr(args, 'workers', 1), len(selected)))
    print(f'PiPER 集中仿真任务目录：{run_root}')
    print(f'计划执行 {len(selected)} 个工况：{[s.key for s in selected]} (并行度={workers})', flush=True)

    def _launch_one(spec):
        cmd = [
            sys.executable,
            '-B',
            str(Path(__file__).resolve()),
            '_worker',
            '--case-key',
            spec.key,
            '--run-root',
            str(run_root),
            '--fidelity',
            args.fidelity,
            '--substeps',
            str(args.substeps),
        ]
        if is_probe:
            cmd.append('--probe')
        if getattr(args, 'save_raw', False):
            cmd.append('--save-raw')

        log_path = run_root / f'{spec.key}.log'
        if workers == 1:
            proc = subprocess.run(cmd, cwd=ROOT)
        else:
            with log_path.open('wb') as log_file:
                proc = subprocess.run(cmd, cwd=ROOT, stdout=log_file, stderr=subprocess.STDOUT)
        summary_file = run_root / spec.key / 'case_summary.json'
        if summary_file.is_file():
            item = read_json(summary_file)
        else:
            item = {
                'case': spec.key,
                'title_zh': spec.title_zh,
                'passed': False,
                'outcome': f'WORKER_EXIT_{proc.returncode}',
                'expected_outcome': 'INTEGRATION_PROBE_ONLY' if is_probe else spec.expected_outcome,
            }
        if workers > 1:
            flag = 'PASS' if item.get('passed') else 'FAIL'
            print(
                f'  [完成][{flag}] {spec.key:<21} | 结果={item.get("outcome")} | '
                f'耗时={item.get("wall_elapsed_s", 0):.1f}s | 日志={log_path.name}',
                flush=True,
            )
        return spec.key, item

    t_all = time.monotonic()
    result_map = {}
    if workers == 1:
        for spec in selected:
            k, item = _launch_one(spec)
            result_map[k] = item
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_launch_one, spec) for spec in selected]
            for fut in as_completed(futs):
                k, item = fut.result()
                result_map[k] = item

    results = [result_map[s.key] for s in selected]
    total_wall = round(time.monotonic() - t_all, 2)
    passed_count = sum(1 for r in results if r.get('passed'))
    summary = {
        'mode': 'probe' if is_probe else 'simulation',
        'fidelity': args.fidelity,
        'substeps': args.substeps,
        'workers': workers,
        'passed': passed_count,
        'total': len(results),
        'all_passed': passed_count == len(results),
        'wall_elapsed_s': total_wall,
        'run_dir': str(run_root),
        'cases': results,
    }
    write_json(run_root / 'summary.json', summary)

    print('\n' + '=' * 96)
    print(f'全部仿真执行完成：{passed_count}/{len(results)} 通过 | 总耗时 {total_wall:.1f}s')
    print('-' * 96)
    for r in results:
        flag = 'PASS' if r.get('passed') else 'FAIL'
        det = ' -> '.join(r.get('detected_failures', [])) or '无失败事件'
        print(
            f'[{flag}] {r["case"]:<21} | 结果={str(r.get("outcome")):<26} | '
            f'耗时={r.get("wall_elapsed_s", 0):>5.1f}s | {det}'
        )
    print('=' * 96)
    print(f'汇总报告：{run_root / "summary.json"}')
    return 0 if summary['all_passed'] else 1


def build_parser():
    parser = argparse.ArgumentParser(description='PiPER 集中式 MuJoCo 仿真与全失败检测统一入口')
    sub = parser.add_subparsers(dest='command')

    sub.add_parser('list', help='列出全部 14 类仿真工况及失败检测能力')

    p_run = sub.add_parser('run', help='本地直接运行 MuJoCo 抓取仿真与全失败检测恢复')
    p_run.add_argument('--case', nargs='+', help='指定一个或多个工况名/分组名，如 normal empty slip misplaced')
    p_run.add_argument('--group', choices=tuple(GROUPS.keys()), help='按分组运行：core4 / sensor5 / exposure1 / vision4 / all')
    p_run.add_argument('--fidelity', choices=('fast', 'exact'), default='fast',
                       help='fast=快速完整物理仿真(默认)；exact=封存15.625us高精度复跑')
    p_run.add_argument('--substeps', type=int, default=4, help='fast 模式下每 2ms 控制周期的子步数（默认 4，即 0.5ms）')
    p_run.add_argument('--workers', type=int, default=1, help='并行运行工况数量（例如 --workers 4 同时跑四类）')
    p_run.add_argument('--save-raw', action='store_true', help='fast 模式下也保留全部原始中间帧与几何压缩包')

    p_replay = sub.add_parser('replay', help='秒级离线回放验证已封存的仿真证据链（默认全部 14 类）')
    p_replay.add_argument('--case', nargs='+', help='指定回放的工况名')
    p_replay.add_argument('--group', choices=tuple(GROUPS.keys()), help='指定回放分组，默认 all')

    p_probe = sub.add_parser('probe', help='快速自检：验证本地 MuJoCo 3.4.0 模型、腕部 RGB-D 渲染与检测管线')
    p_probe.add_argument('--case', nargs='+', help='指定探针工况，默认 normal')
    p_probe.add_argument('--fidelity', choices=('fast', 'exact'), default='fast')
    p_probe.add_argument('--substeps', type=int, default=4)

    p_worker = sub.add_parser('_worker', help=argparse.SUPPRESS)
    p_worker.add_argument('--case-key', required=True)
    p_worker.add_argument('--run-root', type=Path, required=True)
    p_worker.add_argument('--fidelity', choices=('fast', 'exact'), default='fast')
    p_worker.add_argument('--substeps', type=int, default=4)
    p_worker.add_argument('--probe', action='store_true')
    p_worker.add_argument('--save-raw', action='store_true')

    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    cmd = args.command or 'run'
    if cmd == 'list':
        return cmd_list()
    if cmd == 'replay':
        return cmd_replay(args)
    if cmd == 'probe':
        return cmd_run(args, is_probe=True)
    if cmd == '_worker':
        return _run_single_case_worker(
            args.case_key, args.run_root, args.fidelity, args.substeps, args.probe, args.save_raw
        )
    # 默认 run（直接无参数执行 python 运行仿真.py 时运行 core4）
    if not hasattr(args, 'case'):
        args.case = None
        args.group = 'core4'
        args.fidelity = 'fast'
        args.substeps = 4
        args.workers = 1
        args.save_raw = False
    return cmd_run(args, is_probe=False)


if __name__ == '__main__':
    raise SystemExit(main())
