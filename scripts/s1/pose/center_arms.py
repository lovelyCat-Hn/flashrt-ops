"""双臂末端自动对中（应需求：读两末端连线中点相对车体中线的横向偏移，
刚体平移消掉——恒高、姿态锁死、爪间距不变，2026-11-30）。

判定：左右末端中点的 y 偏移（base 系，+y=车体左侧）。>容差则沿 −sign(y)
方向纯横移 |偏移|，规划/下发复用 retract_arms_sync 的管线（IK 逐点+种子
重试+连续性/z 检查 → 14 关节单流共享时间轴）。

用法（PYTHONPATH=/data/galbot/lib flash_pyrt311）：
  python center_arms.py --dry-run      # 只读偏移并打印方案
  python center_arms.py                # 偏移 > 容差则自动对中
  python center_arms.py --tol 0.01 --tcp-speed 0.02
"""
from __future__ import annotations

import argparse
import math
import sys
import time

import numpy as np

try:
    import galbot_sdk.s1 as gm
    from galbot_sdk.s1 import GalbotMotion, GalbotRobot
    sys.path.insert(0, __file__.rsplit("/", 1)[0])
    from retract_arms_sync import plan, read_ee, stream_table
except ImportError as e:
    raise SystemExit(f"依赖缺失（galbot_sdk 或同目录 retract_arms_sync）：{e}")

TOL = 0.004        # 对中容差 m（中点 |y| ≤ 4mm 视为已对中）
MAX_OFFSET = 0.30  # 安全上限：偏移超过此值须 --yes 才执行


def run(robot, motion, *, tol=TOL, tcp_speed=0.02, max_offset=MAX_OFFSET,
        yes=False, dry_run=False, grip=None, settle=True):
    """单阶段执行（pose_prep 链式调用入口）：不 init/shutdown，调用方管理生命周期。
    grip=(width, speed, effort) 时运动全程双爪按该宽度同批下发（保持挤压防滑）。"""
    try:
        time.sleep(1.0 if settle else 0.2)

        ee = {c: read_ee(motion, c) for c in ("right_arm", "left_arm")}
        for c in ee:
            print(f"{c:9s} pos [{', '.join(f'{v:+.4f}' for v in ee[c][0:3])}]")
        mid_y = (ee["right_arm"][1] + ee["left_arm"][1]) / 2.0
        side = "偏左" if mid_y > 0 else "偏右" if mid_y < 0 else "正中"
        print(f"\n连线中点横向偏移：{mid_y*1000:+.1f} mm（{side}）")

        if abs(mid_y) <= tol:
            print(f"已在容差内（≤{tol*1000:.0f}mm），无需对中。")
            return 0
        if abs(mid_y) > max_offset and not (yes or dry_run):
            print(f"⚠ 偏移 {abs(mid_y)*1000:.0f}mm 超安全上限 {max_offset*1000:.0f}mm，"
                  "确认现场后加 --yes 执行", file=sys.stderr)
            return 3

        dist = abs(mid_y)
        move_vec = np.array([0.0, -1.0 if mid_y > 0 else 1.0, 0.0])
        dur = dist / tcp_speed
        print(f"方案：横向{'右移' if mid_y > 0 else '左移'} {dist*1000:.1f} mm，"
              f"{dur:.1f}s（{tcp_speed} m/s），z 与爪间距保持不变")

        if dry_run:
            print("dry-run：不运动。")
            return 0
        if not yes:
            input("确认急停可及后回车开始…")

        t0 = time.monotonic()
        table, dt, j_step_max, z_err_max, _ = plan(
            motion, ee, dist, tcp_speed, common_dir=True, move_vec=move_vec)
        print(f"规划完成：{len(table)} 点 / {len(table)*dt:.1f}s  "
              f"关节步峰值 {j_step_max*1000:.1f}mrad  z 误差峰值 {z_err_max*1000:.2f}mm")

        rc = stream_table(robot, table, dt, grip=grip)
        if rc:
            return rc
        time.sleep(0.5 if settle else 0.25)

        fin = {c: read_ee(motion, c) for c in ("right_arm", "left_arm")}
        fin_y = (fin["right_arm"][1] + fin["left_arm"][1]) / 2.0
        dz = {c: (fin[c][2] - ee[c][2]) * 1000 for c in fin}
        gap0 = float(np.linalg.norm(ee["right_arm"][0:3] - ee["left_arm"][0:3]))
        gap1 = float(np.linalg.norm(fin["right_arm"][0:3] - fin["left_arm"][0:3]))
        print(f"\n对中完成：最终偏移 {fin_y*1000:+.1f} mm（{'合格 ✓' if abs(fin_y) <= tol*2 else '⚠ 超差'}）")
        print(f"  z 漂移 右 {dz['right_arm']:+.1f} / 左 {dz['left_arm']:+.1f} mm  "
              f"爪间距变化 {(gap1-gap0)*1000:+.1f} mm")
        return 0 if abs(fin_y) <= tol * 2 else 5
    except KeyboardInterrupt:
        print("\n已中断", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"对中失败：{exc}", file=sys.stderr)
        return 1


def main():
    ap = argparse.ArgumentParser(description="双臂末端自动对中（横向刚体平移）")
    ap.add_argument("--tol", type=float, default=TOL, help=f"对中容差 m（默认 {TOL}）")
    ap.add_argument("--tcp-speed", type=float, default=0.02, help="末端进给 m/s（默认 0.02 慢速）")
    ap.add_argument("--max-offset", type=float, default=MAX_OFFSET, help=f"偏移安全上限 m（默认 {MAX_OFFSET}）")
    ap.add_argument("--dry-run", action="store_true", help="只读偏移并打印方案，不运动")
    ap.add_argument("--yes", action="store_true", help="跳过回车确认")
    args = ap.parse_args()

    robot, motion = GalbotRobot(), GalbotMotion()
    try:
        if not robot.init(set()):
            print("✗ robot init 失败"); return 2
        if not motion.init():
            print("✗ motion init 失败（service_motion_plan 没跑？）"); return 2
        return run(robot, motion, tol=args.tol, tcp_speed=args.tcp_speed,
                   max_offset=args.max_offset, yes=args.yes, dry_run=args.dry_run)
    finally:
        robot.request_shutdown()
        robot.wait_for_shutdown()
        robot.destroy()


if __name__ == "__main__":
    raise SystemExit(main())
