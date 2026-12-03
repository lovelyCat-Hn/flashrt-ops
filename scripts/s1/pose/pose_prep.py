"""一键姿态准备流（2026-12-01，12-02 增⑤⑥）：单 SDK 会话串联六阶段，中途零停顿——
  ① align_yaw.run    第一步·朝向对齐（match：冻水平误差小的爪，另一爪对齐它）
  ② sync_rotate.run  第二步·持棍转身 θ→90° + 开口轴同步靠齐 y 向水平
  ③ center_arms.run  对中（两末端中点 y → 0，对齐机器人中线）
  ④ grip_close.run   夹爪持续闭合（防钣金件下滑，到目标宽度后保持施压）
  ⑤ retract_arms_sync.run 同步后退到标准平面（--retract-to 档位 FK 出目标
     x 平面，距离自动算，默认 retract_front；挤压沿用④终态夹紧）
  ⑥ turn_shift_seq.run_seq 第6步序列（转身 −16° 绕左端门轴 + 组件右横移
     7cm，两步定案版；挤压沿用④终态；--skip-turn-shift 关）
SDK 只 init/shutdown 一次（不每阶段重启解释器）；姿态全实时读取现算；
任一阶段 rc≠0 立即停链，不带着坏状态继续。restore 不含在内——需要可
重复起点时先手动复位再跑本工具。
poses.yaml `tcp_offset:` 对 ①② 自动生效（12-02：接触点按真实夹持中心
计算，旋转基准=夹持点）；挤压分两档：①②③=轻预压（默认 1% 行程 +
effort 60，12-02 真机验证版）；④=终态闭合+hold 3s，**④ 完成后启动
全程夹爪保持线程（20Hz 重发终态夹紧，补上各阶段规划期的力衰减窗口，
--no-grip-hold 关；关闭时⑤⑥ 自带通道重发）**。

用法（flash_pyrt311 环境）：
  python pose_prep.py --dry-run      # 六阶段依次干跑（零运动，看各段方案）
  python pose_prep.py                # 一次确认后全链自动执行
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
    import center_arms
    import grip_close
    import retract_arms_sync
    import turn_shift_seq
except ImportError as e:
    raise SystemExit(f"依赖缺失（galbot_sdk 或同目录工具）：{e}")

STAGES = [
    ("第一步·朝向对齐", align_yaw.run),
    ("第二步·转身+开口轴靠齐", sync_rotate.run),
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


def main():
    ap = argparse.ArgumentParser(description="一键姿态准备流（对齐→转身靠齐→对中，单 SDK 会话）")
    ap.add_argument("--dry-run", action="store_true", help="三阶段依次干跑（零运动）")
    ap.add_argument("--yes", action="store_true", help="跳过开链确认")
    ap.add_argument("--skip-center", action="store_true", help="跳过③对中")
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
    ap.add_argument("--grip-effort", type=float, default=60.0,
                    help="①②③ 爪夹持力上限 N·m（默认 60=12-02 真机验证配方；"
                         "上限 100，10 会滑件）")
    ap.add_argument("--close-pct", type=float, default=None,
                    help="④ 闭合目标行程百分比 0-100（默认 0=全闭 7mm 憋住件持续施压）")
    ap.add_argument("--close-effort", type=float, default=100.0,
                    help="④⑤ 持续闭合夹持力上限 N·m（默认 100=12-02 真机验证"
                         "配方；头文件上限 100，10 会滑件）")
    ap.add_argument("--close-hold", type=float, default=3.0,
                    help="④ 到目标后保持秒数（-1=持续到 Ctrl-C；默认 3，用户定案"
                         "——夹稳物理 ~1.7s，链内⑤⑥每拍重发无缝接管）")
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

    stages = list(STAGES[:2])
    if not args.skip_center:
        stages.append(STAGES[2])
    stages.append(STAGES[3])
    if not args.skip_retract:
        stages.append(STAGES[4])
    if not args.skip_turn_shift:
        stages.append(STAGES[5])

    close_w = grip_close.W_MIN
    if args.close_pct is not None:
        cp = max(0.0, min(100.0, args.close_pct))
        close_w = (grip_close.W_MIN
                   + cp / 100.0 * (grip_close.W_MAX - grip_close.W_MIN))
    print(f"\n挤压通道：①②③ 轻预压 "
          + (f"{grip[0]*1000:.1f}mm/effort {grip[2]:.0f}" if grip else "不受控")
          + f"  →  ④⑤⑥ 终态夹紧 {close_w*1000:.1f}mm/effort {args.close_effort:.0f}"
          + ("（dry-run 不下发）" if args.dry_run else ""))
    if not args.yes and not args.dry_run:
        input(f"⚠ 全链 {len(stages)} 阶段自动执行、中途不再确认"
              + (f"（双爪全程按 {args.grip_width*1000:.1f}mm 挤压"
                 + (f"，来自 {args.grip_pct:.0f}% 行程" if args.grip_pct is not None else "")
                 + "）" if grip else "")
              + "。确认无遮挡、急停可及后回车…")

    robot, motion = GalbotRobot(), GalbotMotion()
    holder = None
    try:
        if not robot.init(set()):
            print("✗ robot init 失败"); return 2
        if not motion.init():
            print("✗ motion init 失败（service_motion_plan 没跑？）"); return 2

        for title, fn in stages:
            print(f"\n{'=' * 52}\n== {title}\n{'=' * 52}", flush=True)
            kw = {}
            if fn is grip_close.run:
                if args.close_pct is not None:
                    pct = max(0.0, min(100.0, args.close_pct))
                    kw["target"] = (grip_close.W_MIN
                                    + pct / 100.0 * (grip_close.W_MAX - grip_close.W_MIN))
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
            elif grip is not None:
                kw["grip"] = grip
            rc = fn(robot, motion, yes=True, dry_run=args.dry_run,
                    settle=False, **kw)   # 链式：单跑用的 1s 稳定延时压缩到 0.2s
            if rc != 0:
                print(f"\n✗ 阶段失败（rc={rc}）：{title}，停链不继续", file=sys.stderr)
                return rc
            print(f"── {title} 完成 ✓", flush=True)
            if fn is grip_close.run and rc == 0 and not args.dry_run \
                    and not args.no_grip_hold:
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
