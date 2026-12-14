"""场景2 · pick 任务流程编排（随编排推进更新；✔=已实现脚本，□=待编排）。

  pick_step1  对齐+靠齐     ✔（pose_prep ①② 组合）
  pick_step2  拔销拉拔      ✔ 本脚本（沿斜面法线拔出销轴；retract 编排封装）
  pick_step3  双爪滚转贴平  ✔（脱销后自由空间做——件在销上时滚转会刮件面；
                            同时为立件步骤的件面法线估计备准）
  pick_step4  立件旋转      □（sync_stand --pivot-offset 0.15，待编排）
  pick_step5  移放缓存点    □（待编排）

本文件 = pick_step2_unpin.py：retract_arms_sync.run 的编排封装——
  --dir normal（法线=物理前向均值，grip-mount 安装角 20.5 已默认修正）
  负距离=沿 −n̂ 撤离（拔销方向，坡度 28.5° 时 ≈ 后 47% + 上 88%）
  全程双爪挤压防滑（1% 行程 / effort 100 真机配方）
距离 = 销轴穿入深度 + 余量（--distance 默认 50mm）；拔销后如需更多外撤
空间，先跑 reconfig_j6.py（EE 冻结腾 j6 余量）再二次拉拔。

用法（flash_pyrt311 环境）：
  python pick_step2_unpin.py --dry-run
  python pick_step2_unpin.py --yes                    # 默认 50mm
  python pick_step2_unpin.py --distance 0.025 --yes   # 穿入深时加大
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

if True:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    try:
        from galbot_sdk.s1 import GalbotMotion, GalbotRobot
        import retract_arms_sync
    except ImportError as e:
        raise SystemExit(f"依赖缺失（galbot_sdk 或 ../pose 工具）：{e}")

STAGES = [("pick_step2 · 拔销拉拔（沿斜面法线）", retract_arms_sync.run)]


def main():
    ap = argparse.ArgumentParser(description="场景2步骤2：拔销拉拔（单会话编排封装）")
    ap.add_argument("--distance", type=float, default=0.05,
                    help="拔销行程 m（正数，脚本内部转负=沿 −n̂ 撤离；默认 50mm）")
    ap.add_argument("--tcp-speed", type=float, default=0.05,
                    help="末端进给 m/s（默认 0.05）")
    ap.add_argument("--grip-pct", type=float, default=1.0,
                    help="全程双爪挤压行程百分比（默认 1=真机防滑配方）")
    ap.add_argument("--grip-effort", type=float, default=100.0,
                    help="爪夹持力上限 N·m（默认 100=拔销防滑配方）")
    ap.add_argument("--grip-mount", type=float, default=20.5,
                    help="新爪安装角 deg（12-10 实测 20.5；0=旧爪行为）")
    ap.add_argument("--slope-deg", type=float, default=27.0,
                    help="回退法线的坡度假设 deg（默认 27：仰角 90−27=63°，"
                         "防件底蹭承重台；方位角沿用现测；0/负=用现测爪朝向）")
    ap.add_argument("--dry-run", action="store_true", help="只规划打印，不运动")
    ap.add_argument("--yes", action="store_true", help="跳过回车确认")
    args = ap.parse_args()

    if not (0.005 <= args.distance <= 0.35):
        print("✗ --distance 超出合理范围（5mm~350mm）", file=sys.stderr)
        return 3
    pct = max(0.0, min(100.0, args.grip_pct))
    grip_w = 0.007 + pct / 100.0 * (0.11 - 0.007)
    grip = (grip_w, 0.15, args.grip_effort)

    print(f"拔销方案：沿 −n̂ 拉拔 {args.distance*1000:.0f}mm @ {args.tcp_speed} m/s"
          f"（法线已按安装角 {args.grip_mount:.1f}° 修正"
          + (f"；仰角按 {args.slope_deg:.0f}° 坡度假设=90−{args.slope_deg:.0f}"
             f"={90 - args.slope_deg:.0f}°" if args.slope_deg > 0 else "；仰角用现测爪朝向")
          + f"）  挤压 {grip_w*1000:.1f}mm / effort {args.grip_effort:.0f} 全程")
    if not args.yes and not args.dry_run:
        input("⚠ 双臂将沿斜面法线拔销。确认无遮挡、急停可及后回车…")

    robot, motion = GalbotRobot(), GalbotMotion()
    try:
        if not robot.init(set()):
            print("✗ robot init 失败")
            return 2
        if not motion.init():
            print("✗ motion init 失败（service_motion_plan 没跑？）")
            return 2
        for title, fn in STAGES:
            print(f"\n{'=' * 52}\n== {title}\n{'=' * 52}", flush=True)
            rc = fn(robot, motion, move_dir="normal",
                    distance=-args.distance,          # run() 内部：负=沿 −n̂
                    tcp_speed=args.tcp_speed, grip=grip,
                    grip_mount=args.grip_mount,
                    slope_assumed=(args.slope_deg if args.slope_deg > 0 else None),
                    yes=True, dry_run=args.dry_run, settle=False)
            if rc != 0:
                print(f"\n✗ 阶段失败（rc={rc}）：{title}，停链不继续",
                      file=sys.stderr)
                return rc
            print(f"── {title} 完成 ✓")
            time.sleep(0.15)
        print("\n场景2步骤2 完成 ✓")
        return 0
    finally:
        robot.request_shutdown()
        robot.wait_for_shutdown()
        robot.destroy()


if __name__ == "__main__":
    raise SystemExit(main())
