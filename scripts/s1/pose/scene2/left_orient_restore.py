"""场景2 · 工具：单爪朝向复位（位置冻结，仅转姿态；非流程步骤，2026-12-10）。

用途：摇操把机器人摆到工作位（如 pick_2_post）后，把某一只爪的**朝向**
复位到姿态库存档（如 left_slope_ready 贴斜面朝向）——EE 位置全程锁定
（件/接触点不动），只有腕部姿态转过去。右臂/躯干/头部/爪宽一律不动。

与 pose_lib restore --group left_arm 的区别：那个会把整条臂（含位置）
走回存档构型；本工具只要朝向，位置冻结。

目标朝向来源：poses.yaml 档位对应臂的 7 关节 FK 出的四元数（只用姿态，
丢弃存档位置）。

用法（flash_pyrt311 环境）：
  python left_orient_restore.py --dry-run                 # 看转角/方案
  python left_orient_restore.py --yes                     # 默认左臂→left_slope_ready
  python left_orient_restore.py --arm right --pose pick_step1_ref
守卫：EE 位置冻结（≤1.5mm）、限位余量 0.05rad、关节步幅平滑、解精度
验收（SDK IK 松收敛时 GN 兜底）。⚠ 会真实运动单臂腕部，确认无遮挡。
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

if True:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    try:
        import numpy as np
        from galbot_sdk.s1 import GalbotMotion, GalbotRobot
        import galbot_sdk.s1 as gm
        from pose_lib import load_lib
        from align_level import ik_with_retry
        from sync_stand import _is_exact, gn_refine, quat_angle
        from retract_arms_sync import (JOINT_STEP_CAP, LIM_MARGIN, POS_TOL,
                                       load_limits, stream_table)
    except ImportError as e:
        raise SystemExit(f"依赖缺失（galbot_sdk 或 ../pose 工具）：{e}")

CHAINS = ("right_arm", "left_arm")
DT = 1.0 / 30.0
DEG_SPEED = 30.0         # 姿态复位角速度 deg/s


def nlerp(qa, qb, t):
    qa = qa / np.linalg.norm(qa)
    qb = qb / np.linalg.norm(qb)
    if float(np.dot(qa, qb)) < 0.0:
        qb = -qb
    qm = qa + (qb - qa) * t
    return qm / np.linalg.norm(qm)


def fk(motion, chain, q):
    st, fk = motion.forward_kinematics(
        f"{chain}_end_effector_mount_link", "base_link", {chain: q.tolist()})
    if st != gm.MotionStatus.SUCCESS:
        raise RuntimeError(f"{chain} FK 失败")
    return np.array(fk, dtype=float)


def run(robot, motion, *, pose_name="left_slope_ready", arm="left_arm",
        yes=False, dry_run=False):
    lib = load_lib()
    pose = lib["poses"].get(pose_name)
    if pose is None or arm not in pose:
        print(f"✗ poses.yaml 缺档位 {pose_name} 或其 {arm} 段", file=sys.stderr)
        return 6
    lims = load_limits()
    names = [f"{arm}_joint{i}" for i in range(1, 8)]

    q0 = np.array(robot.get_joint_positions(joint_names=names), dtype=float)
    ee0 = fk(motion, arm, q0)                       # 位置冻结基准 + 姿态起点
    q_ref = np.array(pose[arm], dtype=float)
    ee_t = fk(motion, arm, q_ref)
    quat_t = ee_t[3:7] / np.linalg.norm(ee_t[3:7])

    ang = math.degrees(quat_angle(ee0[3:7], quat_t))
    n = max(2, int(math.ceil(ang / DEG_SPEED * 30)))
    print(f"[{arm}] 姿态复位 {ang:.1f}°（位置冻结 @{', '.join(f'{v:+.4f}' for v in ee0[0:3])}）"
          f"→ {n} 点 @30Hz（{n*DT:.1f}s，{DEG_SPEED:.0f}°/s）")
    if ang < 0.5:
        print("朝向已到位（<0.5°），无需动作。")
        return 0

    q_prev = q0.copy()
    pos0 = ee0[0:3]
    rows = []
    for i in range(1, n + 1):
        s = i / n
        s = s * s * (3.0 - 2.0 * s)
        qi = nlerp(ee0[3:7], quat_t, s)
        tgt = np.concatenate([pos0, qi])
        q, err = ik_with_retry(motion, arm, tgt, q_prev)
        if q is None or not _is_exact(motion, arm, tgt, q):
            if q is not None:
                q = gn_refine(motion, arm, tgt, q)
            else:
                q = None
            if q is None:
                print(f"✗ @{ang*s:.1f}° 解不精确：{err or 'GN 不收敛'}",
                      file=sys.stderr)
                return 1
        step = float(np.abs(q - q_prev).max())
        if step > JOINT_STEP_CAP:
            print(f"✗ @{ang*s:.1f}° 关节步 {step:.3f}rad 超帽", file=sys.stderr)
            return 1
        for j, (plb, pub) in enumerate(lims[arm]):
            if not (plb + LIM_MARGIN <= q[j] <= pub - LIM_MARGIN):
                print(f"✗ @{ang*s:.1f}° j{j+1}={q[j]:+.3f} 限位余量不足",
                      file=sys.stderr)
                return 1
        st_f, fkf = motion.forward_kinematics(
            f"{arm}_end_effector_mount_link", "base_link", {arm: q.tolist()})
        fkf = np.array(fkf, dtype=float)
        if float(np.linalg.norm(fkf[0:3] - pos0)) > POS_TOL:
            print(f"✗ @{ang*s:.1f}° 位置漂移 "
                  f"{np.linalg.norm(fkf[0:3]-pos0)*1000:.1f}mm", file=sys.stderr)
            return 1
        rows.append(q)
        q_prev = q
    print(f"规划完成（零运动）：关节步峰值 "
          f"{max(float(np.abs(rows[i+1]-rows[i]).max()) for i in range(len(rows)-1)):.3f} rad")

    other = [c for c in CHAINS if c != arm][0]
    q_other = np.array(robot.get_joint_positions(
        joint_names=[f"{other}_joint{i}" for i in range(1, 8)]), dtype=float)
    table = []
    for q in rows:                                   # 右7+左7，另一臂恒值
        row = [q_other, q] if arm == "left_arm" else [q, q_other]
        table.append(np.concatenate(row))

    if dry_run:
        print(f"dry-run：{len(table)} 点 @30Hz，不运动。")
        return 0
    if not yes:
        input(f"⚠ {arm} 将原地转姿态 {ang:.1f}°（位置冻结，爪体扫掠）。"
              "确认无遮挡、急停可及后回车…")
    for ctrl in (f"{arm}_pvt_ctrl",):
        robot.acquire_controller(ctrl)
        st = robot.start_controller(ctrl.replace("_pvt_ctrl", ""))
        if st is not None and getattr(st, "value", 0) != 0:
            print(f"✗ {ctrl} start 失败：{st}", file=sys.stderr)
            return 6
    print("下发中…")
    rc = stream_table(robot, table, DT)
    if rc:
        print(f"✗ 下发中断 rc={rc}", file=sys.stderr)
        return rc
    time.sleep(0.5)
    fin = fk(motion, arm, np.array(robot.get_joint_positions(
        joint_names=names), dtype=float))
    dpos = float(np.linalg.norm(fin[0:3] - pos0)) * 1000
    dang = math.degrees(quat_angle(fin[3:7], quat_t))
    print(f"完成：位置漂移 {dpos:.2f}mm  姿态残差 {dang:.2f}°  "
          + ("合格 ✓" if dpos <= 2.0 and dang <= 1.0 else "⚠ 超差，检查"))
    return 0 if (dpos <= 2.0 and dang <= 1.0) else 5


def main():
    ap = argparse.ArgumentParser(description="单爪朝向复位（EE 位置冻结，仅转姿态）")
    ap.add_argument("--pose", default="left_slope_ready",
                    help="朝向来源档位（默认 left_slope_ready=贴斜面朝向）")
    ap.add_argument("--arm", choices=["left_arm", "right_arm"], default="left_arm")
    ap.add_argument("--dry-run", action="store_true", help="只规划打印，不运动")
    ap.add_argument("--yes", action="store_true", help="跳过回车确认")
    args = ap.parse_args()

    robot, motion = GalbotRobot(), GalbotMotion()
    try:
        if not robot.init(set()):
            print("✗ robot init 失败")
            return 2
        if not motion.init():
            print("✗ motion init 失败（service_motion_plan 没跑？）")
            return 2
        return run(robot, motion, pose_name=args.pose, arm=args.arm,
                   yes=args.yes, dry_run=args.dry_run)
    finally:
        robot.request_shutdown()
        robot.wait_for_shutdown()
        robot.destroy()


if __name__ == "__main__":
    raise SystemExit(main())
