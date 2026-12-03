# PiPER 机械臂抓取全流程失败检测与自主恢复系统

面向 AgileX PiPER 6-DOF 和腕部 Orbbec Gemini 2 RGB-D 相机的研究项目。机械臂用腕部图像、深度和实测关节反馈判断抓取是否成功，在空抓、滑落或放偏后重定位、重抓。遇到持续失视、关节反馈断流或不可达时，系统停止继续运动。

| 目录或入口 | 用途 |
| --- | --- |
| `运行仿真.py`、`simulation_hub/` | 14 类 MuJoCo 仿真工况、运行入口与归档核验 |
| `抓取.py` | 正常、空抓、滑落和放偏四个核心工况的快捷入口 |
| `simulation/` | 腕部感知、关节时序、抓取恢复及归档的仿真事件 |
| `real_robot/run_autonomous_duck_recovery.py` | 真机抓放、检测与自主恢复流程 |
| `real_robot/fast_grasp/code/robot_service_grasp_fast.py` | Ubuntu 端 SocketCAN 连续保持与抓取控制服务 |

## 离线核验

建议用 Python 3.12。归档核验使用仓库内的仿真事件，包括试提前后的视觉观测。它不读取相机，也不访问 CAN。

```bash
python -m pip install -r requirements.txt
python 运行仿真.py list
python 运行仿真.py replay
python 抓取.py replay --case slip
```

| 分组 | 数量 | 工况 |
| --- | ---: | --- |
| `core4` | 4 | 正常、空抓、搬运滑落、放偏 |
| `sensor5` | 5 | 正常对照、短时断流、长时断流、深度缺失、关节反馈中断 |
| `exposure1` | 1 | 曝光时刻无法配对关节反馈 |
| `vision4` | 4 | 低照度、短时遮挡、持续遮挡、目标不可达 |

## 重新运行 MuJoCo 仿真

仿真使用 **MuJoCo 3.4.0**。`run` 和 `probe` 需要原始 `scene.mjb`，其嵌入网格的再分发许可尚未确认。拥有适用资产时，将它放到 `simulation_hub/assets/`，或把 `scene.mjb` 和仓库中的 `initial.npz` 一起放入 `PIPER_SIM_ASSET_DIR` 指定的目录。入口会校验资产的 SHA-256。Linux 渲染环境可以设置 `MUJOCO_GL=egl`。

```bash
python 运行仿真.py probe
python 运行仿真.py run --group core4
python 运行仿真.py run --group all
```

原始归档中，14 个工况均达到预期结果，其中持续遮挡、长时间断流和不可达等工况的预期结果是锁停或拒绝规划。发布副本通过了 14 类归档核验，并使用原始模型通过了四个分组各一个 MuJoCo 集成探针。探针检查模型加载、渲染和数据链路。仿真事件中的时间和状态属于原始实验。

## 真机代码

原有真机台架为 Ubuntu 22.04、PiPER 及 Gemini 2，机械臂通过 SocketCAN `can0` 连接。原项目记录了 80° 接近竖直的抓取，以及空抓、滑落和放偏三类自主恢复案例。

移植时需安装兼容的 `pyorbbecsdk`，为自己的相机和机器人准备 `real_robot/observation_sparse/` 中的手眼标定和外参，以及实际服务生成的 `maintenance/hardware_active_owner.json`。启动姿态、台面高度和关节限制来自原实验台架，需在新台架重新核对。仓库保留控制服务与算法源码。原设备控制权文件、真机标定、实拍和运行日志留在原实验环境。

可以先用 `python real_robot/run_autonomous_duck_recovery.py --dry-check-ik` 检查示例目标的离线逆运动学。

## 许可

项目原创源码及随附仿真回放数据使用 [MIT 许可证](LICENSE)。MuJoCo、Orbbec SDK 等依赖由其各自项目提供，并遵循原许可。
