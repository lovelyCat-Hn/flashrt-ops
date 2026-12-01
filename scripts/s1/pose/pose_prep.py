"""一键姿态准备流（2026-12-01）：单 SDK 会话串联三阶段，中途零停顿——
  ① align_yaw.run    第一步·朝向对齐（match：冻水平误差小的爪，另一爪对齐它）
  ② sync_rotate.run  第二步·持棍转身 θ→90° + 开口轴同步靠齐 y 向水平
  ③ center_arms.run  对中（两末端中点 y → 0，对齐机器人中线）
SDK 只 init/shutdown 一次（不每阶段重启解释器）；姿态全实时读取现算；
任一阶段 rc≠0 立即停链，不带着坏状态继续。restore 不含在内——需要可
重复起点时先手动复位再跑本工具。

用法（PYTHONPATH=/data/galbot/lib flash_pyrt311）：
  python pose_prep.py --dry-run      # 三阶段依次干跑（零运动，看各段方案）
  python pose_prep.py                # 一次确认后全链自动执行
  python pose_prep.py --skip-center  # 只跑 ①②（不做对中）
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    from galbot_sdk.s1 import GalbotMotion, GalbotRobot
    import align_yaw
    import sync_rotate
    import center_arms
except ImportError as e:
    raise SystemExit(f"依赖缺失（galbot_sdk 或同目录工具）：{e}")

STAGES = [
    ("第一步·朝向对齐", align_yaw.run),
    ("第二步·转身+开口轴靠齐", sync_rotate.run),
    ("对中", center_arms.run),
]


def main():
    ap = argparse.ArgumentParser(description="一键姿态准备流（对齐→转身靠齐→对中，单 SDK 会话）")
    ap.add_argument("--dry-run", action="store_true", help="三阶段依次干跑（零运动）")
    ap.add_argument("--yes", action="store_true", help="跳过开链确认")
    ap.add_argument("--skip-center", action="store_true", help="只跑 ①②，不对中")
    args = ap.parse_args()

    stages = STAGES[:2] if args.skip_center else STAGES
    if not args.yes and not args.dry_run:
        input(f"⚠ 全链 {len(stages)} 阶段自动执行、中途不再确认。"
              "确认无遮挡、急停可及后回车…")

    robot, motion = GalbotRobot(), GalbotMotion()
    try:
        if not robot.init(set()):
            print("✗ robot init 失败"); return 2
        if not motion.init():
            print("✗ motion init 失败（service_motion_plan 没跑？）"); return 2

        for title, fn in stages:
            print(f"\n{'=' * 52}\n== {title}\n{'=' * 52}", flush=True)
            rc = fn(robot, motion, yes=True, dry_run=args.dry_run)
            if rc != 0:
                print(f"\n✗ 阶段失败（rc={rc}）：{title}，停链不继续", file=sys.stderr)
                return rc
            print(f"── {title} 完成 ✓", flush=True)

        print(f"\n全链 {len(stages)} 阶段完成 ✓")
        return 0
    finally:
        robot.request_shutdown()
        robot.wait_for_shutdown()
        robot.destroy()


if __name__ == "__main__":
    raise SystemExit(main())
