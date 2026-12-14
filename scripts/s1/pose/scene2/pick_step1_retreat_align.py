"""场景2 · 新顺序试验：回撤先行 → 对齐+靠齐（单会话试验脚本，2026-12-11）。

  T1  回撤拔销 50mm   retract --dir normal，方向纯假设（坡度 27°→仰角 63°、
                      方位角 0°），与爪当前状态完全解耦
  T2  对齐+靠齐       align_yaw(match) + sync_rotate（原 step1 内容，移到
                      自由空间做）

顺序依据（12-11 用户提案）：retract=刚体平移（爪距/朝向守卫冻结）本就不
需要先对齐；拔销在件贴架的标准位置先做掉（方向确定性最高），所有调整
挪到自由空间。⚠ T2 对齐扫掠时件离料架仅 ~30-50mm，夹持必须已摆正。
⚠ 爪持续夹紧红线（12-11）：三阶段同一 SDK 会话、每阶段都带 grip 下发、
全程 8mm/effort 100 不降力——旧 pick_step1 默认 effort 60=降力，勿混用；
两个独立进程先后跑=会话间隙下发中断，同样不合规。
验证跑几次确认可行后，再把管线顺序改为 回撤→对齐→贴平→平移→立件。

用法（flash_pyrt311）：
  python pick_step1_retreat_align.py --dry-run
  python pick_step1_retreat_align.py --yes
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
        import align_yaw
        import sync_rotate
        import retract_arms_sync
    except ImportError as e:
        raise SystemExit(f"依赖缺失（galbot_sdk 或 ../pose 工具）：{e}")


def stage(title, fn, robot, motion, dry_run, **kw):
    print(f"\n{'=' * 52}\n== {title}\n{'=' * 52}", flush=True)
    rc = fn(robot, motion, yes=True, dry_run=dry_run, settle=False, **kw)
    if rc != 0:
        print(f"\n✗ 阶段失败（rc={rc}）：{title}，停链不继续", file=sys.stderr)
        return rc
    print(f"── {title} 完成 ✓")
    time.sleep(0.15)
    return 0


def main():
    ap = argparse.ArgumentParser(
        description="场景2 新顺序试验：回撤→对齐+靠齐（单会话，爪全程持续夹紧）")
    ap.add_argument("--dry-run", action="store_true", help="只规划打印，不运动")
    ap.add_argument("--yes", action="store_true", help="跳过开链确认")
    ap.add_argument("--distance", type=float, default=0.05,
                    help="回撤行程 m（默认 50mm）")
    ap.add_argument("--slope-deg", type=float, default=27.0,
                    help="回撤仰角坡度假设 deg（默认 27 → 仰角 63°）")
    ap.add_argument("--azim-deg", type=float, default=0.0,
                    help="回撤方位角假设 deg（默认 0=料架方位，与爪状态解耦）")
    ap.add_argument("--tcp-speed", type=float, default=0.05,
                    help="回撤进给 m/s（默认 0.05）")
    ap.add_argument("--grip-mount", type=float, default=20.5,
                    help="新爪安装角 deg（默认 20.5）")
    args = ap.parse_args()

    # 8mm（1% 行程）/ effort 100 全程——对齐阶段也不降力（旧默认 60=泄力）
    grip = (0.007 + 0.01 * (0.11 - 0.007), 0.15, 100.0)

    print("新顺序试验：T1 回撤拔销 "
          f"{args.distance * 1000:.0f}mm（坡度假设 {args.slope_deg:.0f}°→仰角 "
          f"{90 - args.slope_deg:.0f}°、方位假设 {args.azim_deg:.0f}°）→ "
          "T2 对齐+靠齐。爪全程 8mm/effort 100 持续夹紧不泄力。")
    if not args.yes and not args.dry_run:
        input("⚠ 回撤后将在自由空间做对齐扫掠（件离料架仅 ~30-50mm）。"
              "确认夹持已摆正、无遮挡、急停可及后回车…")

    robot, motion = GalbotRobot(), GalbotMotion()
    try:
        if not robot.init(set()):
            print("✗ robot init 失败")
            return 2
        if not motion.init():
            print("✗ motion init 失败（service_motion_plan 没跑？）")
            return 2

        rc = stage("T1 · 回撤拔销（纯假设方向）", retract_arms_sync.run, robot,
                   motion, args.dry_run, move_dir="normal",
                   distance=-args.distance, tcp_speed=args.tcp_speed,
                   grip=grip, grip_mount=args.grip_mount,
                   slope_assumed=args.slope_deg, azim_assumed=args.azim_deg)
        if rc:
            return rc
        for name, fn in (("T2a · yaw 对齐", align_yaw.run),
                         ("T2b · 靠齐（绕 span 轴匹配件面倾角）", sync_rotate.run)):
            rc = stage(name, fn, robot, motion, args.dry_run, grip=grip)
            if rc:
                return rc

        print("\n新顺序试验（回撤→对齐+靠齐）完成 ✓")
        return 0
    finally:
        robot.request_shutdown()
        robot.wait_for_shutdown()
        robot.destroy()


if __name__ == "__main__":
    raise SystemExit(main())
