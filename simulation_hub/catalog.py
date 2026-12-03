"""PiPER 仿真统一工况注册表与失败检测事件字典。

集中管理项目全部 14 类 MuJoCo 仿真场景：
- core4     : 正常抓取、空抓恢复、搬运滑落恢复、放置偏离恢复（4 类核心物理工况）
- sensor5   : 基准对照、相机短断流、相机长断流、深度短缺失、关节反馈丢失（5 类传感器异常）
- exposure1 : 曝光时刻关节丢失导致配对失败（1 类时序配对异常）
- vision4   : 低照度 65%、短时遮挡、持续遮挡、目标过远不可达（4 类视觉与规划异常）

所有工况共用同一套腕部 RGB-D + 实测关节抓取控制器与全量失败检测器。
"""

from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass(frozen=True)
class ScenarioSpec:
    """单个仿真工况的集中元数据与检测验收规则。"""

    key: str
    label: str
    group: str
    title_zh: str
    fault_desc_zh: str
    bridge_kind: str  # physical | sensor | exposure | vision
    protocol_file: str
    archived_report: str
    expected_outcome: str
    expected_attempts: Optional[int]
    required_events: Tuple[str, ...]
    forbidden_events: Tuple[str, ...] = ()
    expected_lift_verdicts: Optional[Tuple[str, ...]] = None
    is_admission_only: bool = False


SCENARIOS: Tuple[ScenarioSpec, ...] = (
    # ---------------- A. 核心物理抓取与失败恢复（4 类） ----------------
    ScenarioSpec(
        key='normal',
        label='N2_normal',
        group='core4',
        title_zh='正常抓取与放置',
        fault_desc_zh='无故障注入；验证正常定位、抓取、试提确认、搬运与放置验收',
        bridge_kind='physical',
        protocol_file='protocol_physical4.json',
        archived_report='gemini2_wrist_view4_v1_20261125',
        expected_outcome='SUCCESS',
        expected_attempts=1,
        required_events=(
            'DESTINATION_FOUND_FROM_WRIST_RGBD',
            'TARGET_FOUND_FROM_WRIST_RGBD',
            'CAMERA_DERIVED_GRASP_PLAN',
            'LIFT_VISUAL_CHECK',
            'HOLDING_FROM_RGB_AND_Q_LIFT',
            'TASK_COMPLETE_FROM_WRIST_RGBD',
        ),
        forbidden_events=(
            'EMPTY_GRASP_CONFIRMED_BY_TABLE_RGBD_AFTER_LIFT',
            'STOP_AND_REOBSERVE_AFTER_HOLD_LOSS',
            'MISPLACEMENT_CONFIRMED_FROM_WRIST_RGBD',
        ),
        expected_lift_verdicts=('HELD',),
    ),
    ScenarioSpec(
        key='empty',
        label='N2_empty',
        group='core4',
        title_zh='空抓检测与重试恢复',
        fault_desc_zh='首次合爪受限导致空抓；抬升视觉检测目标仍在桌面，自动重定位重抓',
        bridge_kind='physical',
        protocol_file='protocol_physical4.json',
        archived_report='gemini2_wrist_view4_v1_20261125',
        expected_outcome='SUCCESS',
        expected_attempts=2,
        required_events=(
            'TARGET_FOUND_FROM_WRIST_RGBD',
            'CAMERA_DERIVED_GRASP_PLAN',
            'LIFT_VISUAL_CHECK',
            'EMPTY_GRASP_CONFIRMED_BY_TABLE_RGBD_AFTER_LIFT',
            'RELOCALIZED_FOR_RETRY',
            'HOLDING_FROM_RGB_AND_Q_LIFT',
            'TASK_COMPLETE_FROM_WRIST_RGBD',
        ),
        expected_lift_verdicts=('EMPTY', 'HELD'),
    ),
    ScenarioSpec(
        key='slip',
        label='N2_slip',
        group='core4',
        title_zh='搬运滑落检测与重抓恢复',
        fault_desc_zh='搬运途中施加 2N 向下扰动致物体滑落；腕部视觉暂停确认失持、桌面重找并重抓',
        bridge_kind='physical',
        protocol_file='protocol_physical4.json',
        archived_report='gemini2_wrist_view4_v1_20261125',
        expected_outcome='SUCCESS',
        expected_attempts=2,
        required_events=(
            'HOLDING_FROM_RGB_AND_Q_LIFT',
            'TRANSPORT_OBSERVATION_PAUSE_REQUESTED',
            'STOP_AND_REOBSERVE_AFTER_HOLD_LOSS',
            'DROPPED_OBJECT_REFOUND_ON_OPEN_TABLE',
            'RELOCALIZED_FOR_RETRY',
            'HOLDING_FROM_RGB_AND_Q_LIFT',
            'TASK_COMPLETE_FROM_WRIST_RGBD',
        ),
        expected_lift_verdicts=('HELD', 'HELD'),
    ),
    ScenarioSpec(
        key='misplaced',
        label='N2_misplaced',
        group='core4',
        title_zh='放错位置检测与纠偏恢复',
        fault_desc_zh='释放后施加 0.35N 扰动推出目标区；放置验收确认偏离并在目标区重抓纠正',
        bridge_kind='physical',
        protocol_file='protocol_physical4.json',
        archived_report='gemini2_wrist_view4_v1_20261125',
        expected_outcome='SUCCESS',
        expected_attempts=2,
        required_events=(
            'HOLDING_FROM_RGB_AND_Q_LIFT',
            'MISPLACEMENT_CONFIRMED_FROM_WRIST_RGBD',
            'PLACEMENT_REGRASP_REQUESTED',
            'RELOCALIZED_FOR_RETRY',
            'HOLDING_FROM_RGB_AND_Q_LIFT',
            'TASK_COMPLETE_FROM_WRIST_RGBD',
        ),
        expected_lift_verdicts=('HELD', 'HELD'),
    ),
    # ---------------- B. 运动中传感器异常检测与恢复（5 类） ----------------
    ScenarioSpec(
        key='nominal_control',
        label='N2_nominal_control',
        group='sensor5',
        title_zh='传感器正常基准对照',
        fault_desc_zh='无传感器异常注入；验证监控管线在正常流下无误报',
        bridge_kind='sensor',
        protocol_file='protocol_sensor5.json',
        archived_report='gemini2_bounded_motion5_v1_20261125',
        expected_outcome='SUCCESS',
        expected_attempts=1,
        required_events=(
            'HOLDING_FROM_RGB_AND_Q_LIFT',
            'TASK_COMPLETE_FROM_WRIST_RGBD',
        ),
        forbidden_events=('STAGE_CAMERA_GAP_STARTED',),
    ),
    ScenarioSpec(
        key='camera_short',
        label='N2_camera_short',
        group='sensor5',
        title_zh='相机短断流检测与保持恢复',
        fault_desc_zh='接近阶段相机短暂断流；控制器锁住当前位置等待新鲜帧恢复后重规划完成',
        bridge_kind='sensor',
        protocol_file='protocol_sensor5.json',
        archived_report='gemini2_bounded_motion5_v1_20261125',
        expected_outcome='SUCCESS',
        expected_attempts=1,
        required_events=(
            'STAGE_CAMERA_GAP_STARTED',
            'STAGE_CAMERA_GAP_DECISION',
            'TASK_COMPLETE_FROM_WRIST_RGBD',
        ),
    ),
    ScenarioSpec(
        key='camera_long',
        label='N2_camera_long',
        group='sensor5',
        title_zh='相机长断流超时安全停机',
        fault_desc_zh='接近阶段相机长时间断流超 5s 预算；拒绝盲动并进入安全未知停机',
        bridge_kind='sensor',
        protocol_file='protocol_sensor5.json',
        archived_report='gemini2_bounded_motion5_v1_20261125',
        expected_outcome='STAGE_CAMERA_GAP_UNKNOWN',
        expected_attempts=1,
        required_events=(
            'STAGE_CAMERA_GAP_STARTED',
            'STAGE_CAMERA_GAP_DECISION',
        ),
    ),
    ScenarioSpec(
        key='depth_missing_short',
        label='N2_depth_missing_short',
        group='sensor5',
        title_zh='深度短暂缺失检测与恢复',
        fault_desc_zh='运行中深度流短暂缺失；保持观察并在深度恢复后正常完成抓取',
        bridge_kind='sensor',
        protocol_file='protocol_sensor5.json',
        archived_report='gemini2_bounded_motion5_v1_20261125',
        expected_outcome='SUCCESS',
        expected_attempts=1,
        required_events=(
            'HOLDING_FROM_RGB_AND_Q_LIFT',
            'TASK_COMPLETE_FROM_WRIST_RGBD',
        ),
    ),
    ScenarioSpec(
        key='joint_loss',
        label='N2_joint_loss',
        group='sensor5',
        title_zh='关节反馈丢失安全停机',
        fault_desc_zh='运动中关节状态流中断；立即检测 STALE_CURRENT_Q6 并安全锁停',
        bridge_kind='sensor',
        protocol_file='protocol_sensor5.json',
        archived_report='gemini2_bounded_motion5_v1_20261125',
        expected_outcome='JOINT_STREAM_UNKNOWN',
        expected_attempts=1,
        required_events=(
            'TARGET_FOUND_FROM_WRIST_RGBD',
        ),
    ),
    # ---------------- C. 曝光配对异常检测（1 类） ----------------
    ScenarioSpec(
        key='joint_loss_exposure',
        label='N2_joint_loss_exposure',
        group='exposure1',
        title_zh='曝光时刻关节配对失败停机',
        fault_desc_zh='相机曝光瞬间关节流缺失导致时间配对失败；记录未配对帧并安全锁停',
        bridge_kind='exposure',
        protocol_file='protocol_exposure1.json',
        archived_report='gemini2_exposure_branch_v1_20261125',
        expected_outcome='JOINT_STREAM_UNKNOWN',
        expected_attempts=1,
        required_events=(
            'TARGET_FOUND_FROM_WRIST_RGBD',
        ),
    ),
    # ---------------- D. 光照、遮挡与不可达规划异常（4 类） ----------------
    ScenarioSpec(
        key='dim65',
        label='N2_dim65',
        group='vision4',
        title_zh='低照度 65% 鲁棒抓取',
        fault_desc_zh='全帧亮度降至 65%；验证视觉检测器在暗光下仍可准确完成抓取与验收',
        bridge_kind='vision',
        protocol_file='protocol_vision2_v2.json',
        archived_report='gemini2_remaining_sim2_v2_20261125',
        expected_outcome='SUCCESS',
        expected_attempts=1,
        required_events=(
            'TARGET_FOUND_FROM_WRIST_RGBD',
            'HOLDING_FROM_RGB_AND_Q_LIFT',
            'TASK_COMPLETE_FROM_WRIST_RGBD',
        ),
    ),
    ScenarioSpec(
        key='occlusion_short',
        label='N2_occlusion_short',
        group='vision4',
        title_zh='搬运短时遮挡暂停恢复',
        fault_desc_zh='搬运途中短暂遮挡镜头；暂停保持并在视野恢复重确认后继续完成放置',
        bridge_kind='vision',
        protocol_file='protocol_vision2_v2.json',
        archived_report='gemini2_remaining_sim2_v2_20261125',
        expected_outcome='SUCCESS',
        expected_attempts=1,
        required_events=(
            'HOLDING_FROM_RGB_AND_Q_LIFT',
            'TRANSPORT_OBSERVATION_PAUSE_REQUESTED',
            'TASK_COMPLETE_FROM_WRIST_RGBD',
        ),
    ),
    ScenarioSpec(
        key='occlusion_persistent',
        label='N2_occlusion_persistent',
        group='vision4',
        title_zh='搬运持续遮挡安全停机',
        fault_desc_zh='搬运途中持续遮挡镜头；无法确认持有状态，拒绝盲动并安全停机',
        bridge_kind='vision',
        protocol_file='protocol_vision4.json',
        archived_report='gemini2_remaining_sim2_v2_20261125',
        expected_outcome='TRANSPORT_STATE_UNKNOWN',
        expected_attempts=1,
        required_events=(
            'HOLDING_FROM_RGB_AND_Q_LIFT',
            'TRANSPORT_OBSERVATION_PAUSE_REQUESTED',
        ),
    ),
    ScenarioSpec(
        key='far_no_plan',
        label='N2_far_no_plan',
        group='vision4',
        title_zh='目标过远无可达规划拒绝',
        fault_desc_zh='目标物超出工作空间可达范围；规划前即检测并安全拒绝，零合爪',
        bridge_kind='vision',
        protocol_file='protocol_vision4.json',
        archived_report='gemini2_remaining_sim2_v2_20261125',
        expected_outcome='NO_CAMERA_DERIVED_GRASP_IK',
        expected_attempts=1,
        required_events=(
            'NO_REACHABLE_COMPLETE_PLAN',
        ),
        is_admission_only=True,
    ),
)

SCENARIO_BY_KEY = {item.key: item for item in SCENARIOS}
SCENARIO_BY_LABEL = {item.label: item for item in SCENARIOS}

GROUPS = {
    'core4': tuple(s.key for s in SCENARIOS if s.group == 'core4'),
    'sensor5': tuple(s.key for s in SCENARIOS if s.group == 'sensor5'),
    'exposure1': tuple(s.key for s in SCENARIOS if s.group == 'exposure1'),
    'vision4': tuple(s.key for s in SCENARIOS if s.group == 'vision4'),
    'all': tuple(s.key for s in SCENARIOS),
}

# 实时控制台输出用的简体中文事件翻译
EVENT_LABELS_ZH = {
    'DESTINATION_FOUND_FROM_WRIST_RGBD': '已通过腕部 RGB-D 定位目标放置区',
    'TARGET_FOUND_FROM_WRIST_RGBD': '已通过腕部 RGB-D 定位抓取目标',
    'RELOCALIZED_FOR_RETRY': '已重新定位目标，准备发起重试抓取',
    'NO_REACHABLE_COMPLETE_PLAN': '[检测拦截] 目标无可达完整抓取 IK，安全拒绝规划',
    'PLAN_SOURCE_REJECTED_REOBSERVE': '[检测拦截] 规划期间目标发生偏移，重新观察定位',
    'TARGET_RELOCALIZED_BEFORE_PLAN': '规划前重新确认目标位姿完成',
    'CAMERA_DERIVED_GRASP_PLAN': '已由视觉位姿生成完整抓取规划',
    'PRELIFT_RGB_CANDIDATE_REFERENCE': '已建立抬升前指尖-物体视觉基准',
    'PRELIFT_RGB_BASELINE': '已记录抬升前 RGB 特征基线',
    'LIFT_VISUAL_CHECK': '正在执行抬升后视觉核验（判别正常持有 / 空抓）',
    'EMPTY_GRASP_CONFIRMED_BY_TABLE_RGBD_AFTER_LIFT': '[失败检测: 空抓] 抬升后确认目标仍在桌面，触发重试恢复',
    'UNRESOLVED_LIFT_REOBSERVE_INSTEAD_OF_GUESS': '[视觉存疑] 抬升视觉未决，回巡检位二次确认而非盲猜',
    'HOLDING_FROM_RGB_AND_Q_LIFT': '抬升验收通过：确认物体已稳定随夹爪提起',
    'TRANSPORT_OBSERVATION_PAUSE_REQUESTED': '[异常检测: 搬运监测] 连续 3 帧夹持视觉异常，立即暂停等待重确认',
    'TRANSPORT_PATH_REPLANNED_AFTER_RECONFIRMATION': '重确认持有有效，已重规划并恢复搬运',
    'TRANSPORT_PATH_REPLANNED_AFTER_CAMERA_GAP': '相机断流恢复，已重规划并恢复搬运',
    'VISUAL_HOLD_LOSS_CANDIDATE': '[失败候选: 滑落/失持] 画面恢复但物体与指尖关系丢失，转桌面确认',
    'STOP_AND_REOBSERVE_AFTER_HOLD_LOSS': '[失败检测: 滑落/失持] 停止搬运并回巡检位搜索掉落物体',
    'DROPPED_OBJECT_REFOUND_ON_OPEN_TABLE': '[恢复定位] 已在桌面重新找到滑落物体，触发重抓恢复',
    'LOW_HOVER_PLACEMENT_PLAN': '已规划低悬停释放路径',
    'TASK_COMPLETE_FROM_WRIST_RGBD': '[验收通过] 腕部 RGB-D 确认物体已稳定落入目标区，任务完成',
    'MISPLACEMENT_CONFIRMED_FROM_WRIST_RGBD': '[失败检测: 放错位置] 腕部 RGB-D 确认物体偏离目标区',
    'PLACEMENT_REGRASP_REQUESTED': '[触发恢复] 请求在目标区重新观察并重抓纠偏',
    'STAGE_CAMERA_GAP_STARTED': '[异常检测: 相机断流] 检测到相机流中断，锁住当前位置等待恢复',
    'STAGE_CAMERA_GAP_DECISION': '[相机恢复判决] 阶段相机断流恢复/超时判决完成',
    'APPROACH_REPLAN_FROM_FRESH_TABLE': '相机恢复后基于最新桌面位姿重规划接近路径',
    'STAGE_MOTION_REPLANNED': '相机恢复后基于最新关节角重规划阶段动作',
    'DESCENT_RETRACTION_STARTED': '下探中遇相机中断，安全撤回高位重定位',
    'DESCENT_TABLE_RELOCALIZED': '撤回高位后已重新定位桌面目标',
    'LOWER_RELEASE_AUTHORIZED_FROM_FRESH_RGB': '下放阶段新鲜视觉复核通过，准许释放',
    'LOWER_RELEASE_RELATION_UNKNOWN': '[检测拦截] 下放视觉关系未确认，禁止盲目释放',
    'PLACEMENT_HISTORY_RESET_AFTER_CAMERA_GAP': '放置验收遇相机中断，清空旧窗口重新采集',
}


def resolve_scenarios(cases=None, group=None):
    """按 --case 或 --group 解析要运行的工况列表（保持注册顺序并去重）。"""
    selected = []
    seen = set()
    if cases:
        for raw in cases:
            for token in raw.split(','):
                name = token.strip()
                if not name:
                    continue
                if name in GROUPS:
                    for key in GROUPS[name]:
                        if key not in seen:
                            seen.add(key)
                            selected.append(SCENARIO_BY_KEY[key])
                elif name in SCENARIO_BY_KEY:
                    if name not in seen:
                        seen.add(name)
                        selected.append(SCENARIO_BY_KEY[name])
                elif name in SCENARIO_BY_LABEL:
                    spec = SCENARIO_BY_LABEL[name]
                    if spec.key not in seen:
                        seen.add(spec.key)
                        selected.append(spec)
                else:
                    valid = ', '.join(list(GROUPS) + list(SCENARIO_BY_KEY))
                    raise ValueError(f'未知仿真工况或分组: {name!r}，可选值: {valid}')
    elif group:
        if group not in GROUPS:
            raise ValueError(f'未知仿真分组: {group!r}，可选值: {", ".join(GROUPS)}')
        selected = [SCENARIO_BY_KEY[k] for k in GROUPS[group]]
    else:
        selected = [SCENARIO_BY_KEY[k] for k in GROUPS['core4']]
    return selected
