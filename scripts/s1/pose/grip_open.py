#!/usr/bin/env python
"""张开 S1 夹爪（单爪/双爪；爪关节组接口 position=宽度米，pyi 三字段均生效）。

与 grip_close.py（持续闭合防滑）互补：本工具用于开爪/复位爪宽——
抓取前备位、脱件后松爪、摆姿态前复位。下发即到目标宽度（张开无件
无挤压语义，不需要斜坡+保持重发；下发保持 hold 秒确保伺服到位）。

用法（flash_pyrt311 环境）：
  python grip_open.py                      # 双爪全开（110mm）
  python grip_open.py --arm right          # 只开右爪
  python grip_open.py --arm right --width 0.05   # 开到指定宽度
"""
from __future__ import annotations

import argparse
import sys
import time

SDK_LIB = "/userdata/update/manual_update/lib"
if sys.path.isdir(SDK_LIB) and SDK_LIB not in sys.path:
    sys.path.insert(0, SDK_LIB)

try:
    import galbot_sdk.s1 as gm
    from galbot_sdk.s1 import GalbotRobot, JointCommand
except ImportError as e:
    raise SystemExit(f"缺 galbot_sdk：{e}")

W_MIN, W_MAX = 0.007, 0.11       # S1 长行程爪出厂行程
HZ = 20.0


def main():
    ap = argparse.ArgumentParser(description="张开 S1 夹爪（关节组接口，宽度米）")
    ap.add_argument("--arm", choices=["right", "left", "both"], default="both",
                    help="开哪只爪（默认 both 双爪）")
    ap.add_argument("--width", type=float, default=W_MAX,
                    help=f"目标宽度 m（默认 {W_MAX}=全开）")
    ap.add_argument("--speed", type=float, default=0.05, help="速度帽 m/s（默认 0.05）")
    ap.add_argument("--effort", type=float, default=30.0, help="夹持力上限 N·m（默认 30）")
    ap.add_argument("--hold", type=float, default=1.5,
                    help="到宽后保持重发秒数（默认 1.5，确保伺服到位）")
    args = ap.parse_args()

    if not (W_MIN <= args.width <= W_MAX):
        print(f"✗ --width 超出爪行程 {W_MIN}–{W_MAX} m", file=sys.stderr)
        return 3
    names = (["right_gripper"] if args.arm == "right"
             else ["left_gripper"] if args.arm == "left"
             else ["right_gripper", "left_gripper"])
    ctrls = [n + "_ctrl" for n in names]

    robot = GalbotRobot()
    try:
        if not robot.init(set()):
            print("✗ robot init 失败")
            return 2
        for n in names:
            g = robot.get_gripper_state(n)
            print(f"{n:14s} 当前宽度 {g.width * 1000:.1f} mm → 目标 "
                  f"{args.width * 1000:.1f} mm")
        for ctrl in ctrls:
            st_a = robot.acquire_controller(ctrl)
            st_s = robot.start_controller(ctrl.replace("_ctrl", ""))
            print(f"[ctrl] {ctrl}: acquire={st_a} start={st_s}")
            if st_s != gm.ControlStatus.SUCCESS:
                print("✗ 爪控制器 start 失败，中止", file=sys.stderr)
                return 6

        print("下发中…")
        nxt = time.perf_counter()
        t_end = time.perf_counter() + args.hold
        while True:
            cmds = []
            for _ in names:
                c = JointCommand()
                c.position = float(args.width)
                c.velocity = float(args.speed)
                c.effort = float(args.effort)
                cmds.append(c)
            st = robot.set_joint_commands(cmds, joint_groups=list(names),
                                          time_from_start_s=round(1.0 / HZ, 6))
            if st is not None and getattr(st, "value", 0) != 0:
                print(f"✗ 爪下发失败：{st}", file=sys.stderr)
                return 4
            if time.perf_counter() >= t_end:
                break
            nxt += 1.0 / HZ
            slp = nxt - time.perf_counter()
            if slp > 0:
                time.sleep(slp)
            else:
                nxt = time.perf_counter()
        time.sleep(0.3)
        ok = True
        for n in names:
            g = robot.get_gripper_state(n)
            d = abs(g.width - args.width) * 1000
            tag = "✓" if d <= 2.0 else "⚠ 未到位"
            if d > 2.0:
                ok = False
            print(f"{n:14s} 终态宽度 {g.width * 1000:.1f} mm（差 {d:.1f}mm）{tag}")
        print("完成 ✓" if ok else "完成 ⚠ 有爪未到位，检查")
        return 0 if ok else 5
    except KeyboardInterrupt:
        print("\n已中断")
        return 130
    finally:
        robot.request_shutdown()
        robot.wait_for_shutdown()
        robot.destroy()


if __name__ == "__main__":
    raise SystemExit(main())
