"""一键姿态准备流（2026-12-01，12-02 增⑤⑥，12-20 增首步躯干抬升）：单 SDK
会话串联，中途零停顿——
  ⓪ lift_torso       躯干抬升到最高（默认 0.732m=12-20 摇操实测顶格
                      0.735−3mm；抬升全程夹爪紧闭=保持线程终态夹紧；
                      --skip-lift 关）
  ① align_yaw.run    第一步·朝向对齐（match：冻水平误差小的爪，另一爪对齐它）
  ② sync_rotate.run  第二步·持棍转身 θ→90° + 开口轴同步靠齐 y 向水平
  ②′ sync_stand.run 立件·修复抓取倾斜（12-20 增，scene2 复用）：绕 span 轴
                      刚体旋转，法线转平=件竖直；φ 现场自适应（最小角根），
                      铰链模式爪位置锁定；--skip-stand 关
  ③ center_arms.run  对中（两末端中点 y → 0，对齐机器人中线）
  ④ grip_close.run   夹爪持续闭合（防钣金件下滑，到目标宽度后保持施压）
  ⑤ retract_arms_sync.run 同步后退到标准平面（--retract-to 档位 FK 出目标
     x 平面，距离自动算，默认 retract_front；挤压沿用④终态夹紧）
  ⑥ turn_shift_seq.run_seq 第6步序列（转身 −10° 绕左端门轴 + 组件右横移
     7cm，两步定案版；挤压沿用④终态；--skip-turn-shift 关）
SDK 只 init/shutdown 一次（不每阶段重启解释器）；姿态全实时读取现算；
任一阶段 rc≠0 立即停链，不带着坏状态继续。restore 不含在内——需要可
重复起点时先手动复位再跑本工具。
poses.yaml `tcp_offset:` 对 ①② 自动生效（12-02：接触点按真实夹持中心
计算，旋转基准=夹持点）；**12-20 定案：全程夹爪保持线程链首即启动、贯穿
全链（20Hz 重发终态夹紧 7mm/effort 100，--no-grip-hold 关）——件悬空场景
规划期与 --step 等待窗零静默；线程在跑时④免跑、各阶段自带爪通道关闭
（单发送者原则；关闭线程时回落为 ①②③ 轻预压 + ④ 闭合 + ⑤⑥ 自带）**。

用法（flash_pyrt311 环境）：
  python pose_prep.py --dry-run      # 六阶段依次干跑（零运动，看各段方案）
  python pose_prep.py                # 一次确认后全链自动执行
  python pose_prep.py --step         # 逐步模式：每阶段前回车确认（会话不断）
  python pose_prep.py --skip-center  # 只跑 ①②
  python pose_prep.py --skip-retract # 不做⑤后退收尾
  python pose_prep.py --skip-turn-shift  # 不做⑥转身+横移序列
"""
from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    from galbot_sdk.s1 import GalbotMotion, GalbotRobot
    import align_yaw
    import sync_rotate
    import sync_stand
    import center_arms
    import grip_close
    import retract_arms_sync
    import turn_shift_seq
    import pose_lib
except ImportError as e:
    raise SystemExit(f"依赖缺失（galbot_sdk 或同目录工具）：{e}")

STAGES = [
    ("第一步·朝向对齐", align_yaw.run),
    ("第二步·转身+开口轴靠齐", sync_rotate.run),
    ("立件·修复抓取倾斜", sync_stand.run),
    ("对中", center_arms.run),
    ("夹爪持续闭合（防滑）", grip_close.run),
    ("同步后退到标准平面", retract_arms_sync.run),
    ("第六步·转身+横移序列", turn_shift_seq.run_seq),
]


class GripHolder(threading.Thread):
    """全程夹爪保持线程（12-03）：④闭稳后启动，20Hz 持续重发终态夹紧
    指令直到链尾——补上各阶段规划期（指令流静默）的力衰减窗口。启动后
    ⑤⑥ 不再自带 grip 通道（单发送者，避免同会话双线程并发写爪）。"""

    def __init__(self, robot, width, speed, effort, hz=20.0):
        super().__init__(daemon=True)
        self.robot = robot
        self.width = float(width)
        self.speed = float(speed)
        self.effort = float(effort)
        self.hz = hz
        self.stop_ev = threading.Event()
        self.err = None

    def run(self):
        nxt = time.perf_counter()
        while not self.stop_ev.is_set():
            try:
                grip_close.send_width(self.robot, self.width, self.speed, self.effort)
            except Exception as exc:
                self.err = str(exc)
                print(f"\n⚠ 夹爪保持线程下发失败：{exc}（停止保持）", file=sys.stderr,
                      flush=True)
                break
            nxt += 1.0 / self.hz
            slp = nxt - time.perf_counter()
            if slp > 0:
                time.sleep(slp)
            else:
                nxt = time.perf_counter()          # 迟到重锚

    def stop(self):
        self.stop_ev.set()
        self.join(timeout=2.0)


def lift_torso(robot, motion, yes=True, dry_run=False, settle=False,
               target=0.73, speed=None, acc=0.05, grip=None):
    """躯干抬升到目标高度（12-20 增）：载着件升起。夹爪全程紧闭——grip=
    (宽度,速度,effort) 给定时先起保持线程再抬升，结束即停线程（后续阶段
    自带通道，单发送者原则）。12-20 改流式：restore_group_sdk 单发阻塞的
    加速度在 SDK 内部不可控、带载起步太冲，改 pose_lib.stream_torso 梯形
    速度曲线（30Hz 逐拍，加速度自控，默认 0.05 m/s²）。"""
    v = speed if speed is not None else 0.2
    if dry_run:
        print(f"[lift] dry-run：躯干抬到 {target*1000:.0f}mm @ {v} m/s"
              f" 加速度 {acc} m/s²"
              + (f"，全程夹紧 {grip[0]*1000:.1f}mm/effort {grip[2]:.0f}"
                 if grip else "，不控爪"))
        return 0
    holder = None
    if grip is not None:
        holder = GripHolder(robot, grip[0], grip[1], grip[2])
        holder.start()
        print(f"[lift] 夹紧保持线程已启动（{grip[0]*1000:.1f}mm/"
              f"effort {grip[2]:.0f} @20Hz，抬升期间不断力）", flush=True)
    def read_h():
        return float(robot.get_joint_positions(
            joint_names=["torso_lift_joint1"])[0])

    def wait_converge(seconds):
        """阻塞返回≠到位（带载有惯性尾）：轮询到 |h−target|≤5mm 或超时。"""
        end = time.monotonic() + seconds
        h = read_h()
        while time.monotonic() < end:
            h = read_h()
            if abs(h - target) <= 0.005:
                return h
            time.sleep(0.1)
        return h

    try:
        h0 = read_h()
        travel = abs(target - h0)
        print(f"[lift] 躯干 {h0:.3f} → {target:.3f} m（行程 {travel*1000:.0f}mm，"
              f"巡航 {v} m/s，加速度 {acc} m/s²）", flush=True)
        rc = 5
        for attempt in (1, 2):     # 第 2 轮=补走残余（12-20 真机：带载惯性尾
            rc = pose_lib.stream_torso(robot, target, cruise=v, acc=acc)
            h = wait_converge(3.0)
            err = abs(h - target)
            print(f"[lift] 第 {attempt} 次下发后收敛轮询：现高 {h:.3f} m"
                  f"（差 {err*1000:.1f}mm）", flush=True)
            if err <= 0.005:
                rc = 0
                break
            if attempt == 1 and err > 0.008:
                print("[lift] 残余 >8mm，补发一次到位指令…", flush=True)
            elif attempt == 1:
                break              # 残余 5-8mm 视为平台响应尾，不再补发
        if rc == 0:
            print(f"[lift] 躯干抬升完成 ✓（现高 {h:.3f} m）", flush=True)
        else:
            print(f"✗ 躯干未到 {target:.3f} m（实停 {h:.3f} m，差 "
                  f"{abs(h-target)*1000:.1f}mm）", file=sys.stderr, flush=True)
        return rc
    finally:
        if holder is not None:
            holder.stop()
            print("[lift] 夹紧保持线程已停（后续阶段自带挤压通道）", flush=True)


def main():
    ap = argparse.ArgumentParser(description="一键姿态准备流（对齐→转身靠齐→对中，单 SDK 会话）")
    ap.add_argument("--dry-run", action="store_true", help="三阶段依次干跑（零运动）")
    ap.add_argument("--yes", action="store_true", help="跳过开链确认")
    ap.add_argument("--step", action="store_true",
                    help="逐步模式：每阶段执行前回车确认（单会话内暂停，"
                         "④ 后的夹持保持线程在等待期间照跑不断力）")
    ap.add_argument("--skip-center", action="store_true", help="跳过③对中")
    ap.add_argument("--skip-stand", action="store_true",
                    help="跳过立件步（②③之间的倾斜修复；scene2 sync_stand 复用）")
    ap.add_argument("--stand-pivot", type=float, default=0.0,
                    help="立件偏轴距离 m（默认 0=铰链模式爪位置锁定；小角度修正"
                         "够用；IK 撞解支墙时加大到 0.12=scene2 管线值）")
    ap.add_argument("--stand-deg-speed", type=float, default=3.0,
                    help="立件角速度 °/s（默认 3.0=scene2 定稿）")
    ap.add_argument("--stand-body-side", choices=("down", "up"), default="down",
                    help="件体相对夹持线的方位：悬挂件=down（12-20 场景1 定案"
                         "默认）。sync_stand 真跑安全闸必需（12-07 空爪教训："
                         "无人工确认的自动根可能把件体扫向台面）")
    ap.add_argument("--skip-lift", action="store_true",
                    help="跳过新增首步躯干抬升")
    ap.add_argument("--torso-target", type=float, default=0.732,
                    help="躯干抬升目标高度 m（默认 0.732 = 12-20 摇操实测顶格 "
                         "0.7350−3mm 余量；URDF 上限 0.735）")
    ap.add_argument("--torso-speed", type=float, default=None,
                    help="躯干抬升巡航速度（默认 0.2=原复位脚本同款）")
    ap.add_argument("--torso-acc", type=float, default=0.05,
                    help="躯干抬升加速度 m/s²（默认 0.05；12-20 用户反馈 SDK "
                         "单发阻塞起步太冲，改流式梯形曲线后加速度自控）")
    ap.add_argument("--skip-retract", action="store_true",
                    help="不跑 ⑤ 同步后退（默认退到 --retract-to 档位的 x 平面）")
    ap.add_argument("--skip-turn-shift", action="store_true",
                    help="不跑 ⑥ 转身+横移序列（默认 turn_shift_seq 两步定案版）")
    ap.add_argument("--retract-to", default="retract_front", metavar="POSE",
                    help="⑤ 的目标档位（距离自动算；默认 retract_front）")
    ap.add_argument("--retract-speed", type=float, default=0.03,
                    help="⑤ 末端进给 m/s（默认 0.03）")
    ap.add_argument("--grip-pct", type=float, default=1.0,
                    help="①②③ 运动全程双爪挤压，行程百分比 0-100（0%%=全闭 7mm，"
                         "100%%=全开 110mm；默认 1=12-02 真机验证配方；给 100=全程"
                         "保持全开等效不挤压）。优先于 --grip-width")
    ap.add_argument("--grip-width", type=float, default=None,
                    help="同 --grip-pct 但用绝对宽度 m（0.007–0.11）")
    ap.add_argument("--grip-speed", type=float, default=0.15, help="爪速度帽 m/s（默认 0.15）")
    ap.add_argument("--grip-effort", type=float, default=100.0,
                    help="①②③ 爪夹持力上限 N·m（12-20 用户定案改 100=与终态"
                         "同档全程紧闭；原 60=12-02 验证配方；上限 100，10 会滑件）")
    ap.add_argument("--close-pct", type=float, default=None,
                    help="④ 闭合目标行程百分比 0-100（默认 0=全闭 7mm 憋住件持续施压）")
    ap.add_argument("--close-width", type=float, default=0.004,
                    help="终态夹紧目标宽度 m（12-20 用户定案 4mm 深压；低于出厂"
                         "下限 7mm 的指令 SDK 是否收下真机才知，拒收则保持线程"
                         "报错并停链；回 7mm 用 --close-width 0.007）")
    ap.add_argument("--close-effort", type=float, default=100.0,
                    help="④⑤ 持续闭合夹持力上限 N·m（默认 100=12-02 真机验证"
                         "配方；头文件上限 100，10 会滑件）")
    ap.add_argument("--close-hold", type=float, default=3.0,
                    help="④ 到目标后保持秒数（-1=持续到 Ctrl-C；默认 3，用户定案"
                         "——夹稳物理 ~1.7s，链内⑤⑥每拍重发无缝接管）")
    ap.add_argument("--gate-fd", type=int, default=None,
                    help="外部放行门（编排器预启本进程用，run_s1_loop_traj "
                         "--wait-nav-fd 同款模式）：SDK init 完成后发 b'R' 并等 "
                         "b'G' 才继续；等待期零爪指令零运动，冷启动被推理时长"
                         "完全覆盖")
    ap.add_argument("--no-grip-hold", action="store_true",
                    help="不启动④后的全程夹爪保持线程（默认开：20Hz 持续重发"
                         "终态夹紧，补上各阶段规划期的力衰减窗口；⑤⑥ 届时"
                         "不再自带 grip 通道）")
    args = ap.parse_args()

    grip = None
    if args.grip_pct is not None:
        pct = max(0.0, min(100.0, args.grip_pct))
        args.grip_width = (grip_close.W_MIN
                           + pct / 100.0 * (grip_close.W_MAX - grip_close.W_MIN))
    if args.grip_width is not None:
        if not (0.007 <= args.grip_width <= 0.11):
            print("✗ --grip-width 超出 S1 爪行程 0.007–0.11 m", file=sys.stderr)
            return 3
        grip = (args.grip_width, args.grip_speed, args.grip_effort)

    stages = list(STAGES[:2])              # ①对齐 ②转身靠齐
    if not args.skip_stand:
        stages.append(STAGES[2])           # 立件（修复抓取倾斜）
    if not args.skip_center:
        stages.append(STAGES[3])           # ③对中
    stages.append(STAGES[4])               # ④夹紧
    if not args.skip_retract:
        stages.append(STAGES[5])           # ⑤后退
    if not args.skip_turn_shift:
        stages.append(STAGES[6])           # ⑥转身+横移
    if not args.skip_lift:
        stages.insert(0, ("躯干抬升到最高", lift_torso))

    close_w = args.close_width
    if args.close_pct is not None:
        cp = max(0.0, min(100.0, args.close_pct))
        close_w = (grip_close.W_MIN
                   + cp / 100.0 * (grip_close.W_MAX - grip_close.W_MIN))
    if not args.dry_run and not args.no_grip_hold:
        print(f"\n挤压通道：全程保持线程 {close_w*1000:.1f}mm/effort "
              f"{args.close_effort:.0f} @20Hz（链首→链尾，唯一爪发送者；"
              "④ 免跑，各阶段自带爪通道关闭，等待窗也持续下发）")
    else:
        print(f"\n挤压通道：抬升段全程夹紧 → ①②③ 轻预压 "
              + (f"{grip[0]*1000:.1f}mm/effort {grip[2]:.0f}" if grip else "不受控")
              + f"  →  ④⑤⑥ 终态夹紧 {close_w*1000:.1f}mm/effort {args.close_effort:.0f}"
              + ("（dry-run 不下发）" if args.dry_run else ""))
    robot, motion = GalbotRobot(), GalbotMotion()
    holder = None
    try:
        if not robot.init(set()):
            print("✗ robot init 失败"); return 2
        if not motion.init():
            print("✗ motion init 失败（service_motion_plan 没跑？）"); return 2

        if args.gate_fd is not None and not args.dry_run:
            import socket
            with socket.socket(fileno=args.gate_fd) as gate:
                gate.sendall(b"R")            # SDK 就绪，编排器可随时放行
                print("[gate] SDK 就绪，等待放行（等待期零爪指令零运动）…",
                      flush=True)
                if gate.recv(1) != b"G":
                    raise SystemExit("未收到放行信号，中止姿态编排")
            print("[gate] 收到放行 G", flush=True)

        # 12-20 定案：保持线程 init 完即启动、贯穿全链（件悬空场景，规划期/
        # --step 等待窗不允許爪指令静默；编排器 q 停推理后，本线程是爪指令
        # 流的第一时间续接者——链首人工确认期间就在憋）；各阶段自带爪通道
        # 届时全部关闭，④ 由线程接管免跑（单发送者原则）。
        if not args.dry_run and not args.no_grip_hold:
            holder = GripHolder(robot, close_w, 0.005, args.close_effort)
            holder.start()
            print(f"\n── 全程夹爪保持线程已启动（{close_w*1000:.1f}mm/"
                  f"effort {args.close_effort:.0f} @20Hz，链首→链尾唯一爪"
                  "发送者，人工确认等待期也持续下发）", flush=True)

        if not args.yes and not args.dry_run:
            input(f"\n⚠ 全链 {len(stages)} 阶段"
                  + ("逐步模式：每阶段执行前还需回车确认" if args.step else "自动执行、中途不再确认")
                  + (f"（双爪全程按 {args.grip_width*1000:.1f}mm 挤压"
                     + (f"，来自 {args.grip_pct:.0f}% 行程" if args.grip_pct is not None else "")
                     + "）" if grip else "")
                  + "。确认无遮挡、急停可及后回车…")

        for title, fn in stages:
            if fn is grip_close.run and holder is not None:
                print(f"\n{'=' * 52}\n== {title}\n{'=' * 52}", flush=True)
                print(f"── ④ 由全程保持线程接管（终态 {close_w*1000:.1f}mm/"
                      f"effort {args.close_effort:.0f} 已在憋紧），跳过", flush=True)
                continue
            if args.step and not args.dry_run:
                hold = "（夹持保持线程运行中）" if holder is not None else ""
                input(f"\n⏸ 即将执行：{title}{hold} —— 回车继续，Ctrl+C 中止…")
            print(f"\n{'=' * 52}\n== {title}\n{'=' * 52}", flush=True)
            kw = {}
            if holder is not None and holder.err is not None:
                print(f"\n✗ 保持线程已停止（{holder.err}），爪力无保障，停链",
                      file=sys.stderr, flush=True)
                return 8
            if fn is grip_close.run:
                kw["target"] = close_w
                kw["allow_below_min"] = close_w < grip_close.W_MIN
                kw["effort"] = args.close_effort
                kw["hold"] = args.close_hold
            elif fn is retract_arms_sync.run:
                kw = {"to_pose": args.retract_to, "tcp_speed": args.retract_speed}
                if holder is None:
                    # 无保持线程时才由⑤自带挤压（终态夹紧档）
                    kw["grip"] = (close_w, 0.005, args.close_effort)
            elif fn is turn_shift_seq.run_seq:
                kw = {"steps": turn_shift_seq.STEPS}
                if holder is None:
                    kw["grip"] = (close_w, 0.005, args.close_effort)
            elif fn is lift_torso:
                kw = {"target": args.torso_target, "acc": args.torso_acc}
                if args.torso_speed is not None:
                    kw["speed"] = args.torso_speed
                if holder is None:
                    kw["grip"] = (close_w, 0.005, args.close_effort)
            elif fn is sync_stand.run:
                kw = {"pivot_d": args.stand_pivot,
                      "deg_speed": args.stand_deg_speed,
                      "body_side": args.stand_body_side,
                      "dip_tol": 0.05}   # 悬挂件立正的自然下垂 ~0.004，零容差误杀小根
                if holder is None:
                    kw["grip"] = (close_w, 0.005, args.close_effort)
            elif grip is not None and holder is None:
                kw["grip"] = grip
            rc = fn(robot, motion, yes=True, dry_run=args.dry_run,
                    settle=False, **kw)   # 链式：单跑用的 1s 稳定延时压缩到 0.2s
            if rc != 0:
                print(f"\n✗ 阶段失败（rc={rc}）：{title}，停链不继续", file=sys.stderr)
                return rc
            print(f"── {title} 完成 ✓", flush=True)
            if (fn is grip_close.run and rc == 0 and not args.dry_run
                    and not args.no_grip_hold and holder is None):
                holder = GripHolder(robot, close_w, 0.005, args.close_effort)
                holder.start()
                print(f"── 夹爪全程保持线程已启动（{close_w*1000:.1f}mm/"
                      f"effort {args.close_effort:.0f} @20Hz；⑤⑥规划期也保持，"
                      "不再自带 grip 通道）", flush=True)

        print(f"\n全链 {len(stages)} 阶段完成 ✓")
        return 0
    finally:
        if holder is not None:
            holder.stop()
            print("── 夹爪保持线程已停止（脚本退出后爪力自然卸载）", flush=True)
        robot.request_shutdown()
        robot.wait_for_shutdown()
        robot.destroy()


if __name__ == "__main__":
    raise SystemExit(main())
