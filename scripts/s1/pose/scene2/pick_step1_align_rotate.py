"""场景2 · pick 任务流程编排（2026-12-10 起建，目录 scene2/）。

任务全流程（随编排推进更新；✔=已实现脚本，□=待编排）：
  pick_step1  对齐+靠齐     ✔ 本脚本（pose_prep ①② 组合：match 对齐 →
                            持棍转身 θ→90° + 开口轴靠 y）
  pick_step2  拔销拉拔      ✔（沿斜面法线拔出销轴，grip-mount 修正）
  pick_step3  双爪滚转贴平  ✔（脱销后自由空间做——件在销上时滚转会刮件面）
  pick_step4  平移回 middle ✔（pick_step4_return_middle.py，纯平移零转向）
  pick_step5  立件旋转等    □（sync_stand --pivot-offset 0.15 待编排）

本文件 = pick_step1_align_rotate.py：
  ① align_yaw.run    match 模式朝向对齐（冻结水平误差小的爪，另一爪对齐它）
  ② sync_rotate.run  持棍转身 θ→90° + 两爪开口轴同步转到 y 向水平（末端共面）

单 SDK 会话串联，pose_prep 同款链式接线（settle=False 零停顿、挤压全程
透传、任一段 rc≠0 立即停链）。逻辑全部 import 自上一级 pose/ 的已验证
脚本（单一事实源零复制）；本脚本只做编排。

用法（flash_pyrt311 环境）：
  python pick_step1_align_rotate.py --dry-run              # 零运动看两段方案
  python pick_step1_align_rotate.py --yes                  # 真跑（默认挤压配方）
  python pick_step1_align_rotate.py --grip-pct 1 --grip-effort 60
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

if True:   # 导入区（保持与 pose_prep 同构）
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    try:
        from galbot_sdk.s1 import GalbotMotion, GalbotRobot
        import align_yaw
        import sync_rotate
        import grip_close
    except ImportError as e:
        raise SystemExit(f"依赖缺失（galbot_sdk 或 ../pose 工具）：{e}")

STAGES = [
    ("① 朝向对齐（match）", align_yaw.run),
    ("② 转身+开口轴靠齐", sync_rotate.run),
]


def main():
    ap = argparse.ArgumentParser(description="场景2步骤1：朝向对齐→转身靠齐（单会话串联）")
    ap.add_argument("--dry-run", action="store_true", help="两段依次干跑（零运动）")
    ap.add_argument("--yes", action="store_true", help="跳过开链确认")
    ap.add_argument("--grip-pct", type=float, default=1.0,
                    help="两段运动全程双爪挤压行程百分比 0-100（默认 1=真机验证"
                         "配方；100=全程保持全开等效不挤压）。优先于 --grip-width")
    ap.add_argument("--grip-width", type=float, default=None,
                    help="同 --grip-pct 但用绝对宽度 m（0.007–0.11）")
    ap.add_argument("--grip-speed", type=float, default=0.15, help="爪速度帽 m/s")
    ap.add_argument("--grip-effort", type=float, default=60.0,
                    help="爪夹持力上限 N·m（默认 60=真机验证配方；上限 100，"
                         "10 会滑件）")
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

    print(f"挤压通道：两段全程 "
          + (f"{grip[0]*1000:.1f}mm / effort {grip[2]:.0f}" if grip else "不受控")
          + ("（dry-run 不下发）" if args.dry_run else ""))
    if not args.yes and not args.dry_run:
        input(f"⚠ 场景2步骤1 共 {len(STAGES)} 段自动执行、中途不再确认。"
              "确认无遮挡、急停可及后回车…")

    robot, motion = GalbotRobot(), GalbotMotion()
    try:
        if not robot.init(set()):
            print("✗ robot init 失败")
            return 2
        if not motion.init():
            print("✗ motion init 失败（service_motion_plan 没跑？）")
            return 2

        for title, fn in STAGES:
            print(f"\n{'=' * 52}\n== 场景2步骤1 · {title}\n{'=' * 52}", flush=True)
            kw = {"grip": grip} if grip is not None else {}
            rc = fn(robot, motion, yes=True, dry_run=args.dry_run,
                    settle=False, **kw)
            if rc != 0:
                print(f"\n✗ 阶段失败（rc={rc}）：{title}，停链不继续",
                      file=sys.stderr)
                return rc
            print(f"── {title} 完成 ✓")
            time.sleep(0.15)

        print(f"\n场景2步骤1 完成 ✓（{len(STAGES)} 段）")
        return 0
    finally:
        robot.request_shutdown()
        robot.wait_for_shutdown()
        robot.destroy()


if __name__ == "__main__":
    raise SystemExit(main())
