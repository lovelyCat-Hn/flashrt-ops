"""场景2 · pick_step5 独立执行：立件旋转（偏轴弧线，角度现场自适应）。

与 pick_pipeline.py 内 step5 同款逻辑：sync_stand.analyze 取正向小角根
（负向是 j6 死方向，12-10 实证 −28° 撞墙；正向扫掠落点在 middle 空地
12-10 真机验证安全），pivot 0.12m 偏轴、默认 3°/s、爪 1%/100。

前提：step1-4 已完成——机器人已在 middle、双爪水平夹件。
用法（flash_pyrt311 环境）：
  python pick_step5_stand.py --dry-run
  python pick_step5_stand.py --yes
  python pick_step5_stand.py --deg-speed 2 --yes        # 更慢
  python pick_step5_stand.py --angle 40 --yes           # 手动指定转角 deg
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

if True:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    try:
        from galbot_sdk.s1 import GalbotMotion, GalbotRobot
        import sync_stand
    except ImportError as e:
        raise SystemExit(f"依赖缺失（galbot_sdk 或 ../pose 工具）：{e}")

GRIP_MOUNT = 20.5   # 新爪安装角 deg（12-10 实测，全链同款）


def main():
    ap = argparse.ArgumentParser(
        description="场景2步骤5：立件旋转（独立执行，自适应正向小角根）")
    ap.add_argument("--dry-run", action="store_true", help="只规划打印，不运动")
    ap.add_argument("--yes", action="store_true", help="跳过回车确认")
    ap.add_argument("--angle", type=float, default=None,
                    help="手动转角 deg（绕 span 轴右手正向；缺省=自适应正向小角根）")
    ap.add_argument("--pivot-offset", type=float, default=0.12,
                    help="偏轴抬高 m（默认 0.12；0.15 家族撞 IK FAULT 墙）")
    ap.add_argument("--deg-speed", type=float, default=3.0,
                    help="立件角速度 deg/s（默认 3）")
    ap.add_argument("--grip-pct", type=float, default=1.0,
                    help="旋转全程双爪挤压行程百分比（默认 1=防滑配方）")
    ap.add_argument("--grip-effort", type=float, default=100.0,
                    help="爪夹持力上限 N·m（默认 100）")
    args = ap.parse_args()

    pct = max(0.0, min(100.0, args.grip_pct))
    grip = (0.007 + pct / 100.0 * (0.11 - 0.007), 0.15, args.grip_effort)

    robot, motion = GalbotRobot(), GalbotMotion()
    try:
        if not robot.init(set()):
            print("✗ robot init 失败")
            return 2
        if not motion.init():
            print("✗ motion init 失败（service_motion_plan 没跑？）")
            return 2

        if args.angle is not None:
            ang_deg = args.angle
            print(f"[step5] 手动指定角 = {ang_deg:+.1f}°")
        else:
            an = sync_stand.analyze(motion, grip_mount_deg=GRIP_MOUNT)
            pos_roots = [r for r in an["roots"] if r > 0.0]
            if not pos_roots:
                print(f"✗ 无正向立件根（roots="
                      f"{[math.degrees(r) for r in an['roots']]}）——"
                      "负向是 j6 步方向", file=sys.stderr)
                return 3
            ang_deg = math.degrees(min(pos_roots))
            print(f"[step5] 目标角自适应 = +{ang_deg:.1f}°（正向小角根，"
                  "与 12-10 真机验证方向一致）")

        if not args.yes and not args.dry_run:
            input(f"⚠ 双臂将绕偏轴立件 {ang_deg:+.1f}°（爪沿弧线扫掠）。"
                  "确认无遮挡、急停可及后回车…")
        return sync_stand.run(robot, motion, angle=ang_deg,
                              pivot_d=args.pivot_offset,
                              deg_speed=args.deg_speed, grip_mount=GRIP_MOUNT,
                              grip=grip, yes=True, dry_run=args.dry_run,
                              settle=False)
    finally:
        robot.request_shutdown()
        robot.wait_for_shutdown()
        robot.destroy()


if __name__ == "__main__":
    raise SystemExit(main())
