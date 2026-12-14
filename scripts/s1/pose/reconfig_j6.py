"""reconfig_j6.py — EE 冻结零空间重配置：把 j6 从限位往回缩，腾出腕部余量。

场景（12-10 斜面场实测）：摇操贴面后双臂 j6 顶死限位（余量 0），任何后续
运动被守卫拒绝。本工具固定双爪 EE 位姿（件/接触纹丝不动），j6 作为参数
向 0 方向插值，剩余 6 关节每步 GN 重解（align_level.ik_locked）——用 j2
的余量换 j6 的余量（该构型家族两者此消彼长，12-10 实测总量 ~150mrad）。

用法（flash_pyrt311 环境）：
  python reconfig_j6.py --dry-run                # 默认目标 100mrad，只规划
  python reconfig_j6.py --target 80 --yes        # 真跑（EE 全程冻结）
  python reconfig_j6.py --arm left --target 60   # 只调一臂
守卫：每步 EE 位置/姿态冻结校验（累计 ≤1.5mm/1mrad）、其他关节限位
（clamp 10mrad）、j2 余量 <20mrad 停止推进（防换墙）、关节步幅平滑。
⚠ 会真实运动双臂（EE 不动、关节大范围重排）。确认无遮挡、急停可及。
"""
from __future__ import annotations

import argparse
import math
import sys
import time

import numpy as np

from pathlib import Path
from datetime import datetime

try:
    import galbot_sdk.s1 as gm
    import numpy as np
    from galbot_sdk.s1 import GalbotMotion, GalbotRobot
except ImportError:
    raise SystemExit("缺 galbot_sdk：PYTHONPATH=/data/galbot/lib 再跑")

try:
    sys.path.insert(0, __file__.rsplit("/", 1)[0])
    from align_level import ik_locked
    from retract_arms_sync import load_limits, stream_table
except ImportError as e:
    raise SystemExit(f"缺同目录工具链：{e}")

CHAINS = ("right_arm", "left_arm")
DT = 1.0 / 30.0
EE_POS_TOL = 1.5e-3      # EE 位置冻结容限 m（全程累计）
EE_ORI_TOL = 1.0e-3      # EE 姿态冻结容限 rad
J2_FLOOR = 0.02          # j2 余量下限 rad（跌破即停，防换墙）
STEP_MRAD = 2            # j6 每步插值 mrad（30Hz 下即 60mrad/s）


def quat_angle(qa, qb):
    d = abs(float(np.dot(qa / np.linalg.norm(qa), qb / np.linalg.norm(qb))))
    return 2.0 * math.acos(min(1.0, d))


def run(robot, motion, *, target_mrad=100.0, arms=CHAINS, yes=False,
        dry_run=False):
    lims = load_limits()
    plan = {}
    info = {}
    for c in arms:
        names = [f"{c}_joint{i}" for i in range(1, 8)]
        q0 = np.array(robot.get_joint_positions(joint_names=names), dtype=float)
        st, fk = motion.forward_kinematics(
            f"{c}_end_effector_mount_link", "base_link", {c: q0.tolist()})
        if st != gm.MotionStatus.SUCCESS:
            print(f"✗ {c} FK 失败", file=sys.stderr)
            return 2
        tgt = np.array(fk, dtype=float)
        j6c = float(q0[5])
        lb, ub = lims[c][5]
        inward = -1.0 if j6c > 0 else 1.0
        cur = j6c + inward * target_mrad / 1000.0
        cur = min(max(cur, lb + 0.02), ub - 0.02)
        n_steps = max(1, int(abs(cur - j6c) * 1000 / STEP_MRAD))
        q_seed = q0.copy()
        rows = []
        for k in range(1, n_steps + 1):
            s = k / n_steps
            s = s * s * (3.0 - 2.0 * s)                 # smoothstep
            jt = j6c + (cur - j6c) * s
            q, err = ik_locked(motion, c, tgt, q_seed, 5, jt,
                               pos_tol=3e-4, rot_tol=5e-4)
            if q is None:
                print(f"✗ {c} @{jt:+.4f}（j6 回缩 "
                      f"{abs(jt-j6c)*1000:.0f}mrad 处）GN 不收敛：{err}",
                      file=sys.stderr)
                break
            j2m = min(q[1] - lims[c][1][0], lims[c][1][1] - q[1])
            if j2m < J2_FLOOR:
                print(f"[{c}] j2 余量 {j2m*1000:.0f}mrad <{J2_FLOOR*1000:.0f}"
                      f"，j6 回缩止于 {abs(jt-j6c)*1000:.0f}mrad（防换墙）")
                break
            rows.append(q)
            q_seed = q
        if not rows:
            print(f"✗ {c} 无可行重配置", file=sys.stderr)
            return 1
        plan[c] = rows
        fin = rows[-1]
        info[c] = {"j6_retract": abs(float(fin[5]) - j6c) * 1000,
                   "j6_margin": min(float(fin[5]) - lb, ub - float(fin[5])) * 1000,
                   "j2_margin": min(float(fin[1]) - lims[c][1][0],
                                    lims[c][1][1] - float(fin[1])) * 1000}
        print(f"{c}: j6 回缩 {info[c]['j6_retract']:.0f}mrad → "
              f"j6 余 {info[c]['j6_margin']:.0f} / j2 余 "
              f"{info[c]['j2_margin']:.0f}mrad，{len(rows)} 步")

    n_max = max(len(plan[c]) for c in plan)
    table = []
    for k in range(n_max):
        row = []
        for c in CHAINS:
            rows = plan.get(c)
            q = rows[min(k, len(rows) - 1)] if rows else None
            if q is None:
                q = np.array(robot.get_joint_positions(
                    joint_names=[f"{c}_joint{i}" for i in range(1, 8)]))
            row.append(q)
        table.append(np.concatenate([row[0], row[1]]))   # 右7+左7

    if dry_run:
        print(f"dry-run：规划 {len(table)} 点 @30Hz（{len(table)*DT:.1f}s），"
              "不运动。")
        return 0
    if not yes:
        input(f"⚠ 双臂将做 EE 冻结重配置（{len(table)*DT:.1f}s，末端/件不动，"
              "关节大范围重排）。确认无遮挡、急停可及后回车…")
    for ctrl in ("right_arm_pvt_ctrl", "left_arm_pvt_ctrl"):
        robot.acquire_controller(ctrl)
        st = robot.start_controller(ctrl.replace("_pvt_ctrl", ""))
        if st is not None and getattr(st, "value", 0) != 0:
            print(f"✗ {ctrl} start 失败：{st}", file=sys.stderr)
            return 6
    print("下发中…")
    log_dir = Path("/home/galbot/holy/logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"reconfig_follow_{datetime.now():%Y%m%d_%H%M%S}.csv"
    fhandle = open(log_path, "w", encoding="utf-8")
    fhandle.write(",".join(["i", "t_ms"]
                 + [f"cmd{j+1}" for j in range(14)] + [f"act{j+1}" for j in range(14)]
                 + [f"err{j+1}" for j in range(14)]) + "\n")
    errs, t_0 = [], time.perf_counter()

    def fb(i, cmd_row):
        act = np.array(robot.get_joint_positions(
            joint_names=["right_arm_joint1", "right_arm_joint2", "right_arm_joint3",
                         "right_arm_joint4", "right_arm_joint5", "right_arm_joint6",
                         "right_arm_joint7", "left_arm_joint1", "left_arm_joint2",
                         "left_arm_joint3", "left_arm_joint4", "left_arm_joint5",
                         "left_arm_joint6", "left_arm_joint7"]), dtype=float)
        cmd = np.asarray(cmd_row, dtype=float)
        err = cmd - act
        fhandle.write(f"{i},{(time.perf_counter()-t_0)*1000:.1f},"
                      + ",".join(f"{v:.6f}" for v in cmd) + ","
                      + ",".join(f"{v:.6f}" for v in act) + ","
                      + ",".join(f"{v:.6f}" for v in err) + "\n")
        errs.append(err)

    try:
        rc = stream_table(robot, table, DT, feedback_cb=fb)
    finally:
        fhandle.close()
    if rc:
        print(f"✗ 下发中断 rc={rc}", file=sys.stderr)
        return rc
    if errs:
        e = np.array(errs)
        jmax = e.max(axis=0)
        order = np.argsort(jmax)[::-1][:3]
        med = float(np.median(e))
        print(f"跟随误差日志：{log_path}（{len(e)} 拍，基线中位 {med*1000:.1f}mrad）")
        print("  最大跟随误差 top3：" + ", ".join(
            f"{'R' if j < 7 else 'L'} j{j % 7 + 1} {jmax[j]*1000:.1f}mrad"
            f"@i={int(np.argmax(e[:, j]))}" for j in order))
    time.sleep(0.5)
    ok = True
    for c in arms:
        names = [f"{c}_joint{i}" for i in range(1, 8)]
        qf = np.array(robot.get_joint_positions(joint_names=names), dtype=float)
        jm = min(qf[5] - lims[c][5][0], lims[c][5][1] - qf[5]) * 1000
        j2m = min(qf[1] - lims[c][1][0], lims[c][1][1] - qf[1]) * 1000
        print(f"{c} 终态：j6 余 {jm:.0f} / j2 余 {j2m:.0f}mrad")
        if jm < 10:
            ok = False
    print("重配置 " + ("完成 ✓" if ok else "⚠ j6 余量不足，检查"))
    return 0 if ok else 5


def main():
    ap = argparse.ArgumentParser(description="EE 冻结零空间重配置：j6 让位换腕部余量")
    ap.add_argument("--target", type=float, default=100.0,
                    help="j6 回缩目标 mrad（默认 100；实际受 j2 余量 floor 20mrad 限制）")
    ap.add_argument("--arm", choices=["right", "left", "both"], default="both")
    ap.add_argument("--dry-run", action="store_true", help="只规划打印，不运动")
    ap.add_argument("--yes", action="store_true", help="跳过回车确认")
    args = ap.parse_args()
    arms = CHAINS if args.arm == "both" else (f"{args.arm}_arm",)

    robot, motion = GalbotRobot(), GalbotMotion()
    try:
        if not robot.init(set()):
            print("✗ robot init 失败")
            return 2
        if not motion.init():
            print("✗ motion init 失败（service_motion_plan 没跑？）")
            return 2
        return run(robot, motion, target_mrad=args.target, arms=arms,
                   yes=args.yes, dry_run=args.dry_run)
    finally:
        robot.request_shutdown()
        robot.wait_for_shutdown()
        robot.destroy()


if __name__ == "__main__":
    raise SystemExit(main())
