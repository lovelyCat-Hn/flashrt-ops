"""夹爪持续闭合（防钣金件下滑，2026-12-01）：双爪作为关节组走
set_joint_commands_batch 关节流——pyi 官方语义：爪关节 position=宽度米、
velocity=速度帽（m/s，生效）、effort=夹持力上限（生效）。宽度从起点
匀速斜坡降到目标（默认降到行程下限=被件憋住后伺服持续施压），到目标后
持续重发保持夹紧，--hold 秒后收尾。

防滑机理：指令宽度 < 件宽 → 爪被件憋住，effort 上限内持续输出夹持力，
件不下滑。

用法（PYTHONPATH=/data/galbot/lib flash_pyrt311）：
  python grip_close.py --dry-run                # 读当前宽度+方案（零下发）
  python grip_close.py                          # 闭到行程下限并保持 5s
  python grip_close.py --target 0.02 --hold 10  # 闭到 2cm 保持 10s
  python grip_close.py --hold -1                # 持续夹紧直到 Ctrl-C
"""
from __future__ import annotations

import argparse
import math
import sys
import time

import numpy as np

try:
    import galbot_sdk.s1 as gm
    from galbot_sdk.s1 import GalbotMotion, GalbotRobot, JointCommand, Trajectory, TrajectoryPoint
except ImportError:
    raise SystemExit("缺 galbot_sdk：PYTHONPATH=/data/galbot/lib 再跑")

GRIP_NAMES = ["right_gripper", "left_gripper"]
CTRLS = ["right_gripper_ctrl", "left_gripper_ctrl"]
W_MIN, W_MAX = 0.007, 0.11       # S1 长行程爪出厂行程（pyi 同值）
HZ = 20.0                        # 下发频率（爪无需 30Hz）
DEFAULT_EFFORT = 10.0            # 夹持力上限（同事同款）


def send_width(robot, width, speed, effort):
    # 爪走 set_joint_commands 组接口（双爪一包，推理线 send_grip_joint 同款；
    # 批 Trajectory 混组=INVALID_INPUT 实证 12-01）
    cmds = []
    for _ in GRIP_NAMES:
        c = JointCommand()
        c.position = float(width)
        c.velocity = float(speed)
        c.effort = float(effort)
        cmds.append(c)
    st = robot.set_joint_commands(cmds, joint_groups=list(GRIP_NAMES),
                                  time_from_start_s=round(1.0 / HZ, 6))
    if st is not None and getattr(st, "value", 0) != 0:
        raise RuntimeError(f"爪下发失败：{st}")


def run(robot, motion, *, target=W_MIN, speed=0.005, hold=5.0, effort=DEFAULT_EFFORT,
        start_width=None, yes=False, dry_run=False, settle=True,
        allow_below_min=False):
    """单阶段执行（pose_prep 链式调用入口）：不 init/shutdown，调用方管理生命周期。
    allow_below_min=True 放开 W_MIN 钳位（12-20 用户定案试 4mm 深压：SDK 是否
    收低于出厂下限 7mm 的指令只有真机知道，拒收则下发报错停链）。"""
    try:
        time.sleep(0.5 if settle else 0.2)
        cur = {}
        for name in GRIP_NAMES:
            g = robot.get_gripper_state(name)
            cur[name] = float(g.width)
        for name in GRIP_NAMES:
            print(f"{name:14s} 当前回读宽度 {cur[name]*1000:.1f} mm")

        w0 = start_width if start_width is not None else max(cur.values())
        if not (W_MIN < w0 <= W_MAX):
            print(f"✗ 起始宽度 {w0*1000:.1f}mm 不在行程内且未给 --start-width，"
                  "（爪回读可能不可靠），请显式指定", file=sys.stderr)
            return 3
        if not allow_below_min:
            target = min(max(target, W_MIN), W_MAX)
        if target >= w0:
            print(f"✗ 目标 {target*1000:.1f}mm ≥ 起始 {w0*1000:.1f}mm（只会张开），拒绝",
                  file=sys.stderr)
            return 3
        ramp_s = (w0 - target) / speed
        print(f"\n方案：双爪宽度 {w0*1000:.1f} → {target*1000:.1f} mm"
              f"（{speed*1000:.1f} mm/s，斜坡 {ramp_s:.1f}s）  "
              f"velocity={speed} effort={effort}（持续夹紧防滑）  "
              f"到目标后保持重发 {('直到 Ctrl-C' if hold < 0 else f'{hold:.1f}s')}")

        if dry_run:
            print("dry-run：不运动。")
            return 0
        if not yes:
            input("⚠ 双爪将持续闭合。确认后回车…")

        for ctrl in CTRLS:
            st_a = robot.acquire_controller(ctrl)
            st_s = robot.start_controller(ctrl.replace("_ctrl", ""))
            print(f"[ctrl] {ctrl}: acquire={st_a} start={st_s}")
            if st_s != gm.ControlStatus.SUCCESS:
                print("✗ 爪控制器 start 失败，中止", file=sys.stderr)
                return 6

        print("下发中…（Ctrl-C 随时停）")
        nxt = time.perf_counter()
        t0 = nxt
        reached_at = None
        try:
            while True:
                el = time.perf_counter() - t0
                w = max(target, w0 - speed * el)
                if w <= target + 1e-9 and reached_at is None:
                    reached_at = time.perf_counter()
                    print(f"到达目标宽度 {target*1000:.1f}mm，进入保持"
                          f"（{'持续到 Ctrl-C' if hold < 0 else f'{hold:.1f}s'}）")
                send_width(robot, w, speed, effort)
                if reached_at is not None and hold >= 0 \
                        and time.perf_counter() - reached_at >= hold:
                    break
                nxt += 1.0 / HZ
                slp = nxt - time.perf_counter()
                if slp > 0:
                    time.sleep(slp)
                else:
                    nxt = time.perf_counter()          # 迟到重锚
        except KeyboardInterrupt:
            print("\n保持中断，停止下发")
        time.sleep(0.3)
        fin = {name: float(robot.get_gripper_state(name).width) for name in GRIP_NAMES}
        for name in GRIP_NAMES:
            print(f"  {name:14s} 收尾回读宽度 {fin[name]*1000:.1f} mm")
        print("完成 ✓")
        return 0
    except KeyboardInterrupt:
        print("\n已中断", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"夹爪持续闭合失败：{exc}", file=sys.stderr)
        return 1


def main():
    ap = argparse.ArgumentParser(description="双爪持续闭合（防滑夹紧，关节流 position=宽度）")
    ap.add_argument("--target", type=float, default=W_MIN,
                    help=f"目标宽度 m（默认 {W_MIN}=行程下限，被件憋住持续施压）")
    ap.add_argument("--target-pct", type=float, default=None,
                    help="目标宽度按行程百分比 0-100（0%%=全闭 7mm，100%%=全开 110mm）；"
                         "给定时覆盖 --target")
    ap.add_argument("--speed", type=float, default=0.005, help="闭合速度 m/s（默认 0.005 慢速）")
    ap.add_argument("--hold", type=float, default=5.0,
                    help="到目标后保持重发秒数（默认 5；-1=持续到 Ctrl-C；0=到即停）")
    ap.add_argument("--effort", type=float, default=30.0,
                    help="夹持力上限 N·m（默认 30；头文件 galbot_robot.hpp 上限 100、"
                         "出厂默认 5——12-02 实测 10 夹钣金件会滑）")
    ap.add_argument("--start-width", type=float, default=None,
                    help="起始宽度 m（默认用爪回读；回读不可靠时必给）")
    ap.add_argument("--allow-below-min", action="store_true",
                    help="放开 7mm 行程下限钳位（试 4mm 深压用；SDK 拒收会报错）")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--yes", action="store_true")
    args = ap.parse_args()
    target = args.target
    if args.target_pct is not None:
        pct = max(0.0, min(100.0, args.target_pct))
        target = W_MIN + pct / 100.0 * (W_MAX - W_MIN)

    robot, motion = GalbotRobot(), GalbotMotion()
    try:
        if not robot.init(set()):
            print("✗ robot init 失败"); return 2
        if not motion.init():
            print("✗ motion init 失败（service_motion_plan 没跑？）"); return 2
        return run(robot, motion, target=target, speed=args.speed, hold=args.hold,
                   effort=args.effort, start_width=args.start_width,
                   yes=args.yes, dry_run=args.dry_run,
                   allow_below_min=args.allow_below_min)
    finally:
        robot.request_shutdown()
        robot.wait_for_shutdown()
        robot.destroy()


if __name__ == "__main__":
    raise SystemExit(main())
