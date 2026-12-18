"""S1 机体专属件：关节表/state 拼装/取图/爪下发/就位 warm（common 收编版 10-30 步2b-2）。

原文=run_s1_loop_traj.py 逐行，搬运不改逻辑。G1 对应件（grab_views/send_grip/
state_from_joints 等 8 处分歧函数）住 common/bodies/g1.py（Phase 3 收编）。

跨模块状态走模块属性回填：`args`/爪标定/相机表由入口 init 后一次回填；
爪状态 dict/计数器（_GRIPJ_* 等）以本模块为唯一持有地（send_grip*
经 `global` 改写的 int 计数器住这里，入口零直读）——

    import common.bodies.s1 as B
    B.args, B.GRIP = args, GRIP
    B.GRIP_WMIN, B.GRIP_WMAX = GRIP_WMIN, GRIP_WMAX   # manifest 爪行程标定
    B.CAM_MAP, B.VIEWS = CAM_MAP, VIEWS               # manifest 相机表
"""
import pathlib
import sys
import time

import cv2
import numpy as np

try:
    from galbot_sdk.s1 import JointCommand, RgbOutputFormat, SensorType
except ImportError:   # 离线纯函数复用零 SDK；取图/爪下发路径须真 SDK（入口同款 import）
    JointCommand = RgbOutputFormat = SensorType = None

_S1_INF = str(pathlib.Path(__file__).resolve().parents[2]
              / "scripts" / "s1" / "inference")
if _S1_INF not in sys.path:
    sys.path.append(_S1_INF)   # 尾部追加勿遮蔽（holy/policies 前科 10-30）
from policies.base import (   # noqa: E402  S1 机体常量（run_s1_loop 同源）
    GRIP_WIDTH_MAX_M, GRIP_WIDTH_MIN_M, HEAD_JOINTS, LEFT_ARM_JOINTS,
    RIGHT_ARM_JOINTS, S1_HOME_POSE, TORSO_JOINTS, gripper_pct_to_width_m,
    gripper_width_m_to_pct)
from common.bodies.vision import head_training_crop, letterbox224  # noqa: E402

# ── 回填占位（入口 init 后赋值；先于此处任何函数调用）──
args = None        # argparse Namespace（do_exec/head_crop/grip_* 全族）
GRIP = None        # 爪标定/状态 dict（None=无爪）；send_grip* 原地改写
GRIP_WMIN = None   # 爪行程标定下限（米；manifest 缺省=出厂 0.007）
GRIP_WMAX = None   # 爪行程标定上限（米；manifest 缺省=出厂 0.11）
CAM_MAP = None     # manifest 相机表 {模型键: SensorType 名}
VIEWS = 3          # 使用的相机数（CAM_MAP 前 VIEWS 个）

# ── 关节表（S1 数据集维序：右臂在前；27 维 state）──
LEFT = LEFT_ARM_JOINTS
RIGHT = RIGHT_ARM_JOINTS
ARM_NAMES = RIGHT + LEFT            # 与 chunk[0:7]+chunk[8:15] 逐位配对
SWERVE_NAMES = [f"swerve_joint{i}" for i in range(1, 9)]   # 占位名（恒喂 0，
                                    # 不参与读——训练里该 8 维无信息，见记忆）
STATE_NAMES = (RIGHT + ["right_gripper"]      # 爪列名=S1 组名（get_gripper_state 键）
               + LEFT + ["left_gripper"]
               + TORSO_JOINTS                 # torso_lift_joint1（高度米）
               + HEAD_JOINTS + SWERVE_NAMES)  # 7+1+7+1+1+2+8 = 27
GRIP_IDX = (7, 15)                  # state 里的夹爪维：SDK 米 → 数据集 0~100%
GRIP_NAMES = ("right_gripper", "left_gripper")   # S1 爪组实名（get/set 端点）
ARM_SLICE = list(range(0, 7)) + list(range(8, 15))   # state 里的臂维（0-6 右 / 8-14 左）

# ── 爪/相机状态（本模块=唯一持有地；dict 原地改写、int 经 global 重绑）──
_LAST_FRAMES = {}     # 相机冻结守卫：逐轮像素级对比（2026-09-24 右臂下压排查引入）
_FREEZE_STREAK = {}

# 爪维关节流的指令 EMA 状态（cmd 行程控制器路已封存 11-03，_GRIP_EMA 随之移除）
_GRIPJ_EMA = {}
# --grip-hold-on-stall 憋死保持状态（每爪独立）：on=保持中；hist=实宽平台窗；
# enters=累计进入次数（汇总打印）；tgt=冻结目标；floor=进入时实宽（外松上限）；
# rail=eff 贴轨连续拍数（自动外松节拍器）；relax_n=累计外松步数（汇总打印）；
# quiet=距上次武装的已发拍数（静默制节拍器）；silent_n=累计静默拍数（汇总打印）
_GRIPJ_HOLD = {}
# --gripj-every 爪通道节拍器（全局连续拍，不随换块复位）
_GRIPJ_TX = 0


def state_from_joints(vals) -> np.ndarray:
    """原始关节读数 → 模型 state：夹爪两维按行程换算 0~100%。

    数据集 state dim7/15 是百分比；SDK 读数是米——直接喂会被归一化成
    恒 ≈闭合（0.11m 当 0.11% 算），模型看到的夹爪状态永远错。
    行程缺省=出厂 0.007/0.11 m（S1 ckpt 无 manifest 标定段，见上）。
    """
    st = np.array(vals, dtype=np.float32)
    if GRIP_WMIN is None or GRIP_WMAX is None:
        print("⚠ 夹爪未标定：SDK 宽度(米)原样进 state，与数据集 0~100% 单位不符!")
        return st
    for i in GRIP_IDX:
        st[i] = float(np.clip((st[i] - GRIP_WMIN)
                              / (GRIP_WMAX - GRIP_WMIN + 1e-9) * 100.0,
                              0.0, 100.0))
    return st


def grip_state_cmd_override(st_raw):
    """--grip-state-cmd：state 夹爪维(7/15)改喂指令值，持物段例外（10-12 修正）。

    数据集 state 爪维语义=跟随段记指令值——喂物理回读=分布漂移（模型全程
    看到滞后/爬坡中的爪宽）。⚠「SDK 回读滞后 6.3-8s」旧说已被 10-13 标定
    翻案（grip_speed_bench 四程：回读时戳新鲜 p50 10ms，伺服守 0.15 m/s）；
    本旗标的行为必要性（10-05/10-08 四跑实证）不受影响。

    ⚠ 持物签名修正（2026-10-12 帧级实锤）：数据集「抓到物体」语义=指令 0%
    + state 被物体撑在 ~33.5%（ep0 t5.1s 起；40 集持物段 state 中位 33.5、
    p10-p90=33.0-33.5 恒定）——模型靠该组合识别「已持物→后撤→交接」。
    闭合后若照喂指令 0% = 把签名抹成「空爪闭紧」（预抓取/释放后分布），
    交接序列永不触发（loop_20261012_165104 实录：L t+5.3s 抓住、模型不后撤、
    R 爪全程 0%·hold）。故分三段：
      开爪/跟随段（指令 >10%）：喂指令值（含回读不可信的整个滞后窗）；
      持物段（指令 <10% 且该爪历史指令峰值 >50% = 开→合全程走完）：
        喂持物签名 33.5（数据集恒定值；SDK 回读在交接关键窗内仍处滞后，弃用）；
      未开过爪的闭合（峰值 ≤50%，如起步双爪 0%）：喂指令值（=空爪闭合，正确）。
    已知限制：释放后（指令仍 0）滞留持物签名——pick 线释放后任务即转 R 臂，
    state 不再参与关键决策，首版接受；空抓（夹空）时也会误报持物，行为=
    提前交接 R，属可接受恢复路径。
    """
    if GRIP is None or not args.grip_state_cmd:
        return st_raw
    st = np.array(st_raw, dtype=np.float32)
    for name, dim in GRIP["names"]:
        sent = GRIP["sent"].get(name)
        if sent is None:
            continue
        peak = GRIP["sent_peak"].get(name, 0.0)
        GRIP["sent_peak"][name] = max(peak, sent)
        if sent < 10.0 and GRIP["sent_peak"][name] > 50.0:
            st[dim] = 33.5
        else:
            st[dim] = sent
    return st


def read_joints(robot, names) -> np.ndarray:
    """S1 关节读取拼装。ARM_NAMES(14)=一次读臂（get_joint_positions 返回请求
    序，按请求序配对——⚠ 序坑在 get_joint_states，此路不踩）；
    STATE_NAMES(27)=臂 + torso/head 真值 + 双爪 get_gripper_state 宽度米
    （state_from_joints 再换算 %）+ swerve 8 维恒 0（训练口径：该 8 维
    常转无信息，喂 0）。
    """
    if len(names) == len(ARM_NAMES):
        vals = robot.get_joint_positions(joint_names=list(names))
        if not vals or len(vals) != len(names):
            raise SystemExit(f"关节读取失败（返回 {len(vals) if vals else 0} 维）")
        return np.array(vals, dtype=np.float32)
    arms = robot.get_joint_positions(joint_names=ARM_NAMES)
    if not arms or len(arms) != len(ARM_NAMES):
        raise SystemExit(f"臂读取失败（返回 {len(arms) if arms else 0} 维）")
    tb_h = robot.get_joint_positions(joint_names=TORSO_JOINTS + HEAD_JOINTS)
    if not tb_h or len(tb_h) != len(TORSO_JOINTS) + len(HEAD_JOINTS):
        raise SystemExit("torso/head 读取失败")
    out = np.zeros(len(STATE_NAMES), dtype=np.float32)
    out[0:7] = arms[0:7]                                   # 右臂
    _g = robot.get_gripper_state(GRIP_NAMES[0])
    out[7] = _g.width if _g is not None else GRIP_WMIN     # 右爪 米
    out[8:15] = arms[7:14]                                 # 左臂
    _g = robot.get_gripper_state(GRIP_NAMES[1])
    out[15] = _g.width if _g is not None else GRIP_WMIN    # 左爪 米
    out[16:19] = tb_h                                      # torso + head2
    return out


def grab_views(robot) -> dict:
    out = {}
    for key, cam in list(CAM_MAP.items())[:VIEWS]:
        d = robot.get_rgb_data(getattr(SensorType, cam),
                               RgbOutputFormat.JPEG, True)
        if not d or not d.get("data"):
            raise SystemExit(f"取图失败: {cam}")
        img = cv2.imdecode(np.frombuffer(d["data"], np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise SystemExit(f"解码失败: {cam}")
        last = _LAST_FRAMES.get(cam)
        _LAST_FRAMES[cam] = img
        if last is not None and np.array_equal(last, img):
            _FREEZE_STREAK[cam] = _FREEZE_STREAK.get(cam, 0) + 1
        else:
            _FREEZE_STREAK[cam] = 0
        if _FREEZE_STREAK[cam] >= 3:
            raise SystemExit(f"⛔ 相机流疑似冻结：{cam} 连续 3 轮逐字节相同"
                             f"（实时流有传感器噪声不可能全等）——观测已失真，"
                             f"停止循环。排查 RT 相机服务")
        _lb = letterbox224(img)
        if args.head_crop and key == "image":
            _lb = head_training_crop(_lb)   # 头图训练裁剪放大（仅头相机）
        out[key] = np.ascontiguousarray(cv2.cvtColor(_lb, cv2.COLOR_BGR2RGB))
    return out


def send_grip_joint(robot, chunk_row, tfs_s, frame=None):
    """--grip-path joint：夹爪 dim7/15 并回 set_joint_commands 流（10-21 P6 破案）。

    同事 infer_policy / lerobot 采集语义原样：position=width_m、
    velocity=速度帽（P6j 实测 0.15→0.1500 被尊重，非 pursuit 追踪）、
    effort=10（同事默认；非 set_gripper_command 路的 30）、tfs 与臂同参。
    「onset=0.12s+行程/速度＋吞令」整条定律属 set_gripper_command 端点
    （P6 三格实证：关节路径 onset≈0.14s 纯 L 与行程无关、密流照跟不冻），
    故 chg/min-interval/send-every/ss/preclose 各门在此全部旁路——每发送拍
    无条件发当前 EMA 值（密流在该路径免费，P6j_dense 实证）。EMA 照带
    （独立状态 _GRIPJ_EMA）。双爪一包：groups=[right_gripper,left_gripper]
    顺序=命令序（P6 单组已验组写安全；group 模式读的顺序坑不适用于写）。

    GRIP["sent"] 照常更新 → --grip-state-cmd / 遥测 / sent_peak 持物签名
    无感知路径切换。

    --grip-hold-on-stall（2026-10-21 力矩碰撞案）：模型按训练语义持物段持续
    发全闭指令，位置伺服每拍重发=斜坡重启反复撞进物体。检测「指令≤实宽−gap
    且实宽平台」→ 改发 进入时实宽−margin 冻结目标@effort_hold（钳位保持；
    ⚠勿逐拍跟随实宽=棘轮碾进，144325 首跑实证）；指令上穿实宽+exit
    （想开爪）→ 恢复流式并清平台史。只改物理下发，不改指令记账。
    自动外松（--grip-hold-relax-mm，095207 定案）：钳位后稳态误差=margin 仍
    使伺服满驱（eff 恒贴饱和轨 100，「有差就追」=位置伺服天性，收 margin 无效
    ——1mm 时 156/159 拍仍贴轨可闻声）。SDK 无阻抗模式，执行侧导纳仿真：eff
    贴轨持续 6 拍→目标外松一步，直到 eff 掉头或目标=进入时实宽（零误差停追）。
    单向只松不紧=无棘轮。
    真静默制（--grip-hold-quiet-n，101418 定案）：外松到零误差后 eff 仍恒贴轨
    100+响（112 拍无衰减）——每拍重发冻结目标虽逐位相同，但 10-20 爪定律=每条
    新令打断在途从头重来，密发把爪永远钉在起步段 settle 不了。进 hold/外松步后
    只发 N 拍即停发该爪（固件执行最后一条收工），读回/退出/外松评估照常。
    --gripj-every 爪通道节流（10-22 合步 A/B 判读）：仅物理下发被节流，
    状态机照常每拍跑（窗口墙钟不变）。
    """
    if GRIP is None:
        return None
    if not args.do_exec:
        return "dry（不下发）"
    global _GRIPJ_TX
    _tx = True
    if args.gripj_every > 1:
        _tx = _GRIPJ_TX % args.gripj_every == 0
        _GRIPJ_TX += 1
    parts = []
    cmds, groups = [], []
    for _ni, (name, dim) in enumerate(GRIP["names"]):
        if frame is not None:
            # 爪随臂宏步管线（2026-10-26）：帧值已在上游行准备中 EMA+插帧，
            # 此处只钳位——二次 EMA 会双滤波
            p = float(np.clip(frame[_ni], 0.0, 100.0))
        else:
            p = float(np.clip(chunk_row[dim], 0.0, 100.0))
            if args.grip_ema_alpha > 0:
                prev = _GRIPJ_EMA.get(name)
                p = p if prev is None else \
                    args.grip_ema_alpha * p + (1.0 - args.grip_ema_alpha) * prev
                _GRIPJ_EMA[name] = p
        GRIP["sent"][name] = p   # 记模型意图（state-cmd/sent_peak 语义不变；
                                 # hold 只改物理下发，不改指令记账）
        w = GRIP["wmin"] + p / 100.0 * (GRIP["wmax"] - GRIP["wmin"])
        _gs = robot.get_gripper_state(name)
        w_sent, eff_sent, vel_sent, _tag = w, 10.0, GRIP["speed"], ""
        _skip = False
        if args.grip_hold_on_stall and _gs is not None:
            phys = _gs.width
            h = _GRIPJ_HOLD.setdefault(name, {"on": False, "hist": [],
                                              "enters": 0, "tgt": None,
                                              "floor": None,
                                              "rail": 0, "relax_n": 0,
                                              "quiet": 0, "silent_n": 0})
            # 双史窗口：(实宽, 本拍指令是否够深)。进入须「实宽平台」∧「深指令
            # 持续满窗」——150603 死锁教训：爪静停开位时模型刚下合令，只看
            # 当拍深指令会误进（onset 未到爪还没动）→ 冻结在开位=意图永不上
            # 穿 exit 门、爪全程不闭合。满窗深指令=「给了 onset+行程时间仍到
            # 不了」才算真憋死；自由爪满窗前早动了，平台破即不进。
            h["hist"].append((phys,
                              w <= phys - args.grip_hold_gap_mm / 1000.0))
            _win = max(2, int(args.grip_hold_window))
            while len(h["hist"]) > _win:
                del h["hist"][:-_win]
            _plateau = (len(h["hist"]) >= _win and
                        (max(p for p, _ in h["hist"])
                         - min(p for p, _ in h["hist"])) * 1000.0
                        <= args.grip_hold_plateau_mm)
            _deep_all = all(d for _, d in h["hist"])
            if h["on"]:
                if w >= phys + args.grip_hold_exit_mm / 1000.0:
                    h["on"] = False
                    h["hist"].clear()   # 退出清史：再进须新平台（防近阈闪断）
                    h["tgt"] = None
                    h["floor"] = None
                    h["rail"] = 0
                    h["quiet"] = 0
                    _tag = " HOLD退出"
            elif _plateau and _deep_all:
                h["on"] = True
                h["enters"] += 1
                # 进入时冻结目标（144325 教训：逐拍跟随 实宽−margin=棘轮
                # 碾进；冻结后刚性物同样钉死、软物最多压进 margin 一次）
                h["tgt"] = max(0.0,
                               phys - args.grip_hold_margin_mm / 1000.0)
                h["floor"] = phys   # 外松上限=进入时实宽（零误差=停追静音）
                h["quiet"] = 0      # 重新武装：进 hold 先发满 quiet-n 拍
                _tag = " HOLD进入"
            if h["on"]:
                if args.grip_hold_relax_mm > 0 and h["floor"] is not None:
                    # eff 闭环自动外松（执行侧导纳仿真，095207 实证：1mm 误差
                    # 仍伺服满驱 eff 恒贴轨=「有差就追」天性，收 margin 治不了
                    # 声）。贴轨满 6 拍→目标外移一步；eff 掉头或到进入时实宽
                    # （零误差）即停。单向只松不紧=无棘轮回旋余地。先于
                    # w_sent 赋值：步进当拍即按新目标下发。
                    if _gs.effort >= args.grip_hold_relax_eff:
                        h["rail"] += 1
                    else:
                        h["rail"] = 0
                    if h["rail"] >= 6 and h["tgt"] < h["floor"] - 1e-6:
                        h["tgt"] = min(h["floor"],
                                       h["tgt"] + args.grip_hold_relax_mm
                                       / 1000.0)
                        h["rail"] = 0
                        h["relax_n"] += 1
                        h["quiet"] = 0   # 外松步重新武装：发满 quiet-n 拍
                        _tag = f" HOLD松{h['tgt'] * 1000:.1f}"
                # 目标恒定=稳态误差恒为 margin（观测 093335：误差即伺服持续
                # 内顶驱动力，故 margin 1mm+保持段速度帽放软双管压声）
                w_sent = h["tgt"]
                if args.grip_effort_hold > 0:
                    eff_sent = args.grip_effort_hold
                if args.grip_hold_vel > 0:
                    vel_sent = min(args.grip_hold_vel, GRIP["speed"])
                _tag = _tag or " HOLD"
                if args.grip_hold_quiet_n > 0:
                    # 静默制（101418 定案）：外松到零误差 eff 仍恒贴轨+响——
                    # 每拍重发虽逐位相同，但 10-20 爪定律=每条新令打断在途
                    # 从头重来，密发把爪永远钉在起步段 settle 不了。发满
                    # quiet-n 拍后本爪退出指令包=真静默，让最后一条走完收工；
                    # 读回/退出/外松评估照常（不依赖发送）。
                    if h["quiet"] >= args.grip_hold_quiet_n:
                        _skip = True
                        h["silent_n"] += 1
                        _tag = " HOLD静"
                    else:
                        h["quiet"] += 1
        c = JointCommand()
        c.position = float(w_sent)
        c.velocity = float(vel_sent)        # 速度帽语义：恒速段被钳在此值
        c.effort = float(eff_sent)
        if not _skip and _tx:   # 静默制/节流：该爪本拍退出指令包（读回照常）
            cmds.append(c)
            groups.append(name)
        # eff 回读单位未知（144325 实证：饱和轨 100、全开 114mm 也 100，
        # 头文件 "Newtons" 被推翻）——只当负载/堵转指示，勿按牛顿判读
        _phys = (f" 实{_gs.width * 1000:.1f}mm eff{_gs.effort:.1f}"
                 if _gs is not None else " 实?")
        if not _tx and not _skip:
            _tag = f"{_tag} 跳" if _tag else " 跳"
        parts.append(f"{name[0].upper()} {p:.1f}%→{w_sent * 1000:.0f}mm@j"
                     f"{_phys}{_tag}")
    if not cmds:    # 双爪皆静默：本拍无指令包
        return "  ".join(parts) + " j静"
    st = robot.set_joint_commands(cmds, joint_groups=groups,
                                  time_from_start_s=tfs_s)
    ok = str(st).startswith("ControlStatus.SUCCESS")
    return "  ".join(parts) + (" jOK" if ok else
                               f" j{str(st).replace('ControlStatus.', '')}")


def _warm_grip_widths() -> dict:
    """warm 目标爪宽（m），按组名。config/s1.toml [warm_pose].grip_width_m=
    [左宽 m, 右宽 m]（poses.yaml grippers 同序，双爪不对称时用）优先，钳
    [wmin, wmax]；未配=双爪同宽（grip_pct 线性换算）。"""
    lo, hi = GRIP_WIDTH_MIN_M, GRIP_WIDTH_MAX_M
    gw = S1_HOME_POSE.get("grip_width_m")
    if gw is not None:
        return {"left_gripper": min(max(float(gw[0]), lo), hi),
                "right_gripper": min(max(float(gw[1]), lo), hi)}
    w = gripper_pct_to_width_m(S1_HOME_POSE["grip_pct"])
    return {"left_gripper": w, "right_gripper": w}


def s1_warm(robot, tag: str) -> bool:
    """就位/归位 warm（G1 g1_pose_warmup·send_warm 机制内嵌，2026-10-29 移植）。

    G1 流程=手跑 warmup 脚本；S1 移植版内嵌同款：set_joint_positions is_blocking
    限速——臂+头 @0.15 rad/s → 段间 1s → torso @0.2（升降柱，高度米语义）→
    双爪关节流一次全开。⚠ 严禁快照/链钳快移复位（10-29 run_s1_loop 版
    1.5 rad/s 链钳被用户判「一瞬间复位」，10× 超速；本函数=治愈版）。
    目标=S1_HOME_POSE（policies/base.py 烘档=clean_ready_224_1028 全 47 集
    首帧逐关节中位，in-distribution 起点；config/s1.toml [warm_pose] 入口
    覆盖回填，爪宽支持 grip_width_m=[左,右] 米不对称）。
    """
    tgt = ([float(v) for v in S1_HOME_POSE["right_arm"]]
           + [float(v) for v in S1_HOME_POSE["left_arm"]]
           + [float(v) for v in S1_HOME_POSE["head"]])
    st = robot.set_joint_positions(
        tgt, joint_names=RIGHT_ARM_JOINTS + LEFT_ARM_JOINTS + HEAD_JOINTS,
        is_blocking=True, speed_rad_s=0.15, timeout_s=45.0)
    print(f"[warm] {tag} 臂+头 @0.15 rad/s → {st}")
    if not str(st).startswith("ControlStatus.SUCCESS"):
        return False
    time.sleep(1.0)                      # G1 send_warm 节奏：段间 1s
    st = robot.set_joint_positions(
        [float(S1_HOME_POSE["torso"])], joint_names=list(TORSO_JOINTS),
        is_blocking=True, speed_rad_s=0.2, timeout_s=45.0)
    print(f"[warm] {tag} torso @0.2 → {st}")
    if not str(st).startswith("ControlStatus.SUCCESS"):
        return False
    _widths = _warm_grip_widths()
    _cmds = []
    for _g in GRIP_NAMES:                # 双爪一包（关节流，速度帽/effort 生效）
        _c = JointCommand()
        _c.position = float(_widths[_g])
        _c.velocity = float(args.grip_speed)
        _c.effort = float(args.grip_effort)
        _cmds.append(_c)
    st = robot.set_joint_commands(_cmds, joint_groups=list(GRIP_NAMES),
                                  time_from_start_s=0.0)
    print(f"[warm] {tag} 双爪 左{_widths['left_gripper'] * 1000:.0f}/"
          f"右{_widths['right_gripper'] * 1000:.0f} mm → {st}")
    return str(st).startswith("ControlStatus.SUCCESS")
