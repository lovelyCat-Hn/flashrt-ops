"""场景2 · pick 全流程一键编排（step1-6；12-18 重排：拔销先行+step6 翻肘）。

  step1  拔销拉拔 50mm    retract --dir normal（方向完全由料台几何定：
                          仰角 90−--unpin-slope-deg(27)=63°、方位
                          --unpin-azim-deg=0，与爪姿态零耦合——12-18 定案，
                          现测方向偏浅/偏航是刮件底根源）
  step2  对齐+靠齐        align_yaw(match) + sync_rotate（自由空间做；
                          爪全程 1%/100 不泄力——12-11 红线，60=泄力滑件）
  step3  双爪滚转贴平     物理前向对 28.5° 斜面法线（位置冻结）
  step4  平移回 middle    pns_move_relative --pos（子进程，零转向构造保证）
  step5  立件旋转         sync_stand 偏轴 0.12（爪走弧线，角度现场自适应）
  step6  翻肘纠正+收身    j4 变号 EE 冻结迁移（反关节→正常分支，件零
                          位移）→ 无缝衔接 −x 收身到 tuck_front_x=0.60
                          标记平面（12-18 实证：料架前翻肘需先让位，
                          正常管线顺序下前伸空间由 step1-4 已挣得）

会话结构：单臂 SDK 会话贯穿 1/2/3/5/6（零冷启动零停顿）；step4 底盘为独立
nav 子进程（SWERVE 控制器切换本属 nav 会话），臂会话挂起等待。任一步
rc≠0 立即停链。立件目标角现场自适应（analyze 小角根），方向已在 middle
自由空间验证安全（件体下扫 ~20cm 落在空地，料架远在 1.4m 外）。

用法（flash_pyrt311 环境）：
  python pick_pipeline.py --dry-run          # 全链干跑（step4 亦只查可达）
  python pick_pipeline.py                    # 真跑（开链前一次总确认）
  python pick_pipeline.py --skip-middle      # 跳过 step4（不复位到 middle）
  python pick_pipeline.py --no-tuck          # step6 只翻肘不收身
  python pick_pipeline.py --unpin-distance 0.03
⚠ 全链带件假设：双爪已夹钣金件、件在销轴上、机器人于 pick_2 站位。
"""
from __future__ import annotations

import argparse
import inspect
import json
import math
import subprocess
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
        import grip_close
        import retract_arms_sync
        import sync_stand
    except ImportError as e:
        raise SystemExit(f"依赖缺失（galbot_sdk 或 ../pose 工具）：{e}")

NAV = Path("/home/galbot/holy/scripts/s1/nav/pns_move_relative.py")
POINTS = Path("/home/galbot/holy/data/s1_nav_points.json")
Grip = tuple[float, float, float]


def run_stage(title, fn, *, robot=None, motion=None, dry_run=False, **kw):
    print(f"\n{'=' * 52}\n== {title}\n{'=' * 52}", flush=True)
    call_kw = {"yes": True, "dry_run": dry_run}
    if "settle" in inspect.signature(fn).parameters:
        call_kw["settle"] = False
    call_kw.update(kw)
    rc = fn(robot, motion, **call_kw)
    if rc != 0:
        print(f"\n✗ 阶段失败（rc={rc}）：{title}，停链不继续", file=sys.stderr)
        return rc
    print(f"── {title} 完成 ✓")
    time.sleep(0.15)
    return 0


def stage4_middle(speed, dry_run):
    db = json.loads(POINTS.read_text(encoding="utf-8"))
    mid = db["points"].get("middle")
    if mid is None:
        print("✗ 点位文件缺 middle", file=sys.stderr)
        return 6
    cmd = [sys.executable, str(NAV), "--pos", f"{mid['x']:.4f}", f"{mid['y']:.4f}",
           "--speed", str(speed), "--omni"]
    if dry_run:
        cmd.append("--dry-run")
    print(f"\n{'=' * 52}\n== pick_step4 · 平移回 middle（零转向，朝向钉当前值）\n{'=' * 52}",
          flush=True)
    rc = subprocess.call(cmd)
    if rc != 0:
        print(f"\n✗ 阶段失败（rc={rc}）：step4 平移，停链不继续", file=sys.stderr)
        return rc
    print("── pick_step4 · 平移回 middle 完成 ✓")
    time.sleep(0.15)
    return 0


def main():
    ap = argparse.ArgumentParser(description="场景2 pick 全流程（step1-6 一键链）")
    ap.add_argument("--dry-run", action="store_true", help="全链干跑（零运动）")
    ap.add_argument("--yes", action="store_true", help="跳过开链确认")
    ap.add_argument("--skip-middle", action="store_true", help="跳过 step4 平移")
    ap.add_argument("--no-tuck", action="store_true",
                    help="step6 只翻肘不收身（默认收到 tuck_front_x=0.60 平面）")
    ap.add_argument("--until", type=int, default=6, metavar="N",
                    help="只跑前 N 步就停（1=拔销 2=含对齐靠齐 3=含贴平"
                         " 4=含平移 5=含立件；默认 6=全链）")
    ap.add_argument("--unpin-distance", type=float, default=0.10,
                    help="step1 拔销行程 m（默认 100mm）")
    ap.add_argument("--unpin-slope-deg", type=float, default=27.0,
                    help="step2 回退法线的坡度假设 deg（默认 27：仰角 90−27=63°"
                         "，比真销轴偏 +1.5° 让件底让开承重台；"
                         "step3 贴平仍按 --slope-deg 真值，互不影响）")
    ap.add_argument("--unpin-azim-deg", type=float, default=0.0,
                    help="step2 拔销方位角假设 deg（默认 0=料台正对底盘 +x；"
                         "12-18 定案：料台几何固定，方向与爪姿态解耦）")
    ap.add_argument("--slope-deg", type=float, default=28.5,
                    help="料架斜面角度 deg（默认 28.5）")
    ap.add_argument("--grip-mount", type=float, default=20.5,
                    help="新爪安装角 deg（默认 20.5；0=旧爪行为）")
    ap.add_argument("--pivot-offset", type=float, default=0.12,
                    help="step5 立件偏轴抬高 m（默认 0.12；step1-4 后构型族实测"
                         " 0.15 左臂 θ≈39° 撞 IK 服务 FAULT 墙，0.12 全绿余量最好）")
    ap.add_argument("--deg-speed", type=float, default=3.0,
                    help="step5 立件角速度 deg/s（默认 3）")
    ap.add_argument("--roll-speed", type=float, default=4.0,
                    help="step3 滚转贴平角速度 deg/s（默认 4，12-18 从 20 逐步放慢）")
    args = ap.parse_args()

    def mk_grip(w, eff):
        return (w, 0.15, eff)

    grip_pull = mk_grip(0.007 + 0.01 * (0.11 - 0.007), 100.0)    # ①② 前段全程 1%/100
    grip_stand = mk_grip(0.007 + 0.01 * (0.11 - 0.007), 100.0)   # ⑤ 立件 1%/100

    print("场景2 pick 全链：step1 拔销 "
          f"{args.unpin_distance*1000:.0f}mm（仰角 {90-args.unpin_slope_deg:.0f}°"
          f"/方位 {args.unpin_azim_deg:.0f}° 料台假设）→ step2 对齐靠齐 "
          "→ step3 滚转贴平 "
          + ("→ step4 平移回 middle" if not args.skip_middle else "（跳过 step4）")
          + f" → step5 立件 {args.pivot_offset*100:.0f}cm 偏轴 @ {args.deg_speed}°/s"
          + ("" if args.until <= 5 else
             (f" → step6 翻肘纠正" + ("" if args.no_tuck else " + 收身到 tuck_front_x 平面")))
          + (f"（本次只跑到 step{args.until}）" if args.until < 6 else ""))
    print(f"安装角修正 δ={args.grip_mount:.1f}°（法线族全链生效）")
    if not args.yes and not args.dry_run:
        input("⚠ 全链 6 步自动执行、中途不再确认（拔销/立件扫掠/倒车盲区）。"
              "确认无遮挡、急停可及后回车…")

    robot, motion = GalbotRobot(), GalbotMotion()
    try:
        if not robot.init(set()):
            print("✗ robot init 失败")
            return 2
        if not motion.init():
            print("✗ motion init 失败（service_motion_plan 没跑？）")
            return 2

        rc = run_stage("pick_step1 · 拔销拉拔", retract_arms_sync.run, robot=robot,
                       motion=motion, dry_run=args.dry_run, move_dir="normal",
                       distance=-args.unpin_distance, tcp_speed=0.05,
                       grip=grip_pull, grip_mount=args.grip_mount,
                       slope_assumed=args.unpin_slope_deg,
                       azim_assumed=args.unpin_azim_deg)
        if rc:
            return rc
        if args.until <= 1:
            print("\n场景2 pick 按要求止于 step1（拔销）✓")
            return 0
        rc = run_stage("pick_step2 · 对齐+靠齐", _step_align, robot=robot,
                       motion=motion, dry_run=args.dry_run, grip=grip_pull)
        if rc:
            return rc
        if args.until <= 2:
            print("\n场景2 pick 按要求止于 step2（对齐+靠齐）✓")
            return 0
        import pick_step3_flat_roll
        rc = run_stage("pick_step3 · 双爪滚转贴平", pick_step3_flat_roll.run,
                       robot=robot, motion=motion, dry_run=args.dry_run,
                       slope_deg=args.slope_deg, normal_azim=0.0,
                       grip_mount=args.grip_mount, deg_speed=args.roll_speed)
        if rc:
            return rc
        if args.until <= 3:
            print("\n场景2 pick 按要求止于 step3（贴平）✓")
            return 0
        if not args.skip_middle:
            rc = stage4_middle(0.15, args.dry_run)
            if rc:
                return rc
        if args.until <= 4:
            print("\n场景2 pick 按要求止于 step4（平移回 middle）✓")
            return 0

        # step5：立件目标角现场自适应。只取正小角根——负向（−124.5 家族）
        # 是 j6 死方向（−28° 撞墙，12-10 真机实证）；正向下扫落点在 middle
        # 空地已真机验证安全（sync_stand 打印的 ⚠ 是通用几何猜测，不适用本场）
        an = sync_stand.analyze(motion, grip_mount_deg=args.grip_mount)
        pos_roots = [r for r in an["roots"] if r > 0.0]
        if not pos_roots:
            print(f"✗ step5：无正向立件根（roots="
                  f"{[math.degrees(r) for r in an['roots']]}）——负向是 j6 死方向",
                  file=sys.stderr)
            return 3
        ang_deg = math.degrees(min(pos_roots))
        print(f"[step5] 目标角自适应 = +{ang_deg:.1f}°（正向小角根，"
              "与 12-10 真机验证方向一致）")
        rc = run_stage("pick_step5 · 立件旋转（偏轴弧线）", sync_stand.run,
                       robot=robot, motion=motion, dry_run=args.dry_run,
                       angle=ang_deg, pivot_d=args.pivot_offset,
                       deg_speed=args.deg_speed, grip_mount=args.grip_mount,
                       grip=grip_stand)
        if rc:
            return rc
        if args.until <= 5:
            print("\n场景2 pick 按要求止于 step5（立件）✓")
            return 0

        # step6：翻肘纠正（反关节→正常分支，EE/件零位移）+ 无缝收身到
        # 标记平面。诊断零运动先行：该位姿不可翻肘会结构性拒绝并停链
        import pick_step6_unflip
        rc = run_stage("pick_step6 · 翻肘纠正+收身", pick_step6_unflip.run,
                       robot=robot, motion=motion, dry_run=args.dry_run,
                       tuck=None if args.no_tuck else True)
        if rc:
            return rc

        print(f"\n场景2 pick 全链完成 ✓（step1-6）")
        return 0
    finally:
        robot.request_shutdown()
        robot.wait_for_shutdown()
        robot.destroy()


def _step_align(robot, motion, *, grip, dry_run, **_):
    for fn in (align_yaw.run, sync_rotate.run):
        kw = {"grip": grip} if grip is not None else {}
        rc = fn(robot, motion, yes=True, dry_run=dry_run, settle=False, **kw)
        if rc != 0:
            return rc
        time.sleep(0.15)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
