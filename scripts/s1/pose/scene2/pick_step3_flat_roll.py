"""场景2 · pick 任务流程编排（随编排推进更新；✔=已实现，□=待编排）。

  pick_step1  对齐+靠齐     ✔（pose_prep ①② 组合）
  pick_step2  双爪滚转贴平  ✔ 本脚本
  pick_step3  拔销拉拔      □（retract --dir normal --grip-mount 20.5，待编排）

本文件 = pick_step3_flat_roll.py：拔销脱件后把掌面贴平拉回来
（件在销上时滚转会刮件面，故排在拔销之后）。
语义：各爪**绕自己的开口轴**（法兰 y，绕 y 滚转不改变开口轴 → 不破坏
step1 对齐成果）滚转，把物理前向（法兰x·cosδ − 法兰z·sinδ，δ=grip-mount
安装角 12-10 实测 20.5）对到斜面法线（into-slope，--slope-deg 默认 28.5、
--normal-azim 默认 0）。EE 位置全程冻结（件/接触不动）；双臂一条 30Hz
流同步；若开口轴与目标法线过近（滚转不定义）则报错退出。

用法（flash_pyrt311 环境）：
  python pick_step2_flat_roll.py --dry-run
  python pick_step2_flat_roll.py --yes
  python pick_step2_flat_roll.py --slope-deg 28.5 --grip-mount 20.5 --yes
⚠ 会真实运动双臂腕部（位置不动、姿态滚转）。确认无遮挡、急停可及。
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
        from align_level import ik_with_retry
        from sync_stand import _is_exact, gn_refine, quat_angle, quat_mul, axis_quat
        from retract_arms_sync import (JOINT_STEP_CAP, LIM_MARGIN, POS_TOL,
                                       load_limits, stream_table)
    except ImportError as e:
        raise SystemExit(f"依赖缺失（galbot_sdk 或 ../pose 工具）：{e}")

CHAINS = ("right_arm", "left_arm")
DT = 1.0 / 30.0
DEG_SPEED = 4.0          # 滚转角速度 deg/s（12-18 从 20→8→4 逐步放慢：真机用户反馈）
PF_PROJ_FLOOR = 0.05     # 目标法线在 ⊥开口轴 平面投影的最小长度（滚转可定义性）


def fk(motion, chain, q):
    st, f = motion.forward_kinematics(
        f"{chain}_end_effector_mount_link", "base_link", {chain: q.tolist()})
    if st != gm.MotionStatus.SUCCESS:
        raise RuntimeError(f"{chain} FK 失败")
    return np.array(f, dtype=float)


def run(robot, motion, *, slope_deg=28.5, normal_azim=0.0, grip_mount=20.5,
        deg_speed=None, yes=False, dry_run=False):
    lims = load_limits()
    elev_t = math.radians(slope_deg - 90.0)          # into-slope 法线仰角
    az = math.radians(normal_azim)
    pf_t = np.array([math.cos(elev_t) * math.cos(az),
                     math.cos(elev_t) * math.sin(az),
                     math.sin(elev_t)])
    print(f"目标掌面法线（into-slope）：坡度 {slope_deg:.1f}° 方位 "
          f"{normal_azim:+.1f}° → [{', '.join(f'{v:+.3f}' for v in pf_t)}]")

    plan = {}
    for c in CHAINS:
        names = [f"{c}_joint{i}" for i in range(1, 8)]
        q0 = np.array(robot.get_joint_positions(joint_names=names), dtype=float)
        ee = fk(motion, c, q0)
        ee[3:7] /= np.linalg.norm(ee[3:7])
        Rm = quat_to_R_local(ee[3:7])
        y_ax = Rm[:, 1].copy()                       # 开口轴（安装角不改变 y）
        cd, sd = math.cos(math.radians(grip_mount)), math.sin(math.radians(grip_mount))
        pf = Rm[:, 0] * cd - Rm[:, 2] * sd           # 物理前向
        pf /= np.linalg.norm(pf)
        pf_p = pf_t - float(np.dot(pf_t, y_ax)) * y_ax
        ln = float(np.linalg.norm(pf_p))
        if ln < PF_PROJ_FLOOR:
            print(f"✗ {c}：目标法线与开口轴过近（投影 {ln:.3f}），滚转不定义",
                  file=sys.stderr)
            return 3
        pf_p /= ln
        dot = max(-1.0, min(1.0, float(np.dot(pf, pf_p))))
        sinv = float(np.dot(np.cross(pf, pf_p), y_ax))
        droll = math.atan2(sinv, dot)                # 绕开口轴的带符号滚转角
        if abs(droll) < math.radians(0.1):
            print(f"{c}: 已贴平（滚转 {math.degrees(droll):+.2f}°<0.1°），跳过")
            plan[c] = []
            continue
        print(f"{c}: 物理前向 仰角 "
              f"{math.degrees(math.asin(max(-1.0, min(1.0, float(pf[2]))))):+.1f}° "
              f"→ 目标 {slope_deg - 90.0:+.1f}°，绕开口轴滚转 "
              f"{math.degrees(droll):+.2f}°（位置冻结 "
              f"@{', '.join(f'{v:+.4f}' for v in ee[0:3])}）", flush=True)
        n = max(2, int(math.ceil(abs(math.degrees(droll)) / (deg_speed or DEG_SPEED) * 30)))
        q_tgt0 = quat_mul(axis_quat(y_ax, droll), ee[3:7])
        rows = []
        q_prev = q0.copy()
        pos0 = ee[0:3]
        for i in range(1, n + 1):
            s = i / n
            s = s * s * (3.0 - 2.0 * s)
            qi = quat_mul(axis_quat(y_ax, droll * s), ee[3:7])
            qi /= np.linalg.norm(qi)
            tgt = np.concatenate([pos0, qi])
            q, err = ik_with_retry(motion, c, tgt, q_prev)
            if q is None or not _is_exact(motion, c, tgt, q):
                q = gn_refine(motion, c, tgt, q if q is not None else q_prev)
                if q is None:
                    print(f"✗ {c}@{math.degrees(droll)*s:.2f}° 解不精确："
                          f"{err or 'GN 不收敛'}", file=sys.stderr)
                    return 1
            step = float(np.abs(q - q_prev).max())
            if step > JOINT_STEP_CAP:
                print(f"✗ {c}@{math.degrees(droll)*s:.2f}° 关节步 {step:.3f}rad",
                      file=sys.stderr)
                return 1
            for j, (plb, pub) in enumerate(lims[c]):
                if not (plb + LIM_MARGIN <= q[j] <= pub - LIM_MARGIN):
                    print(f"✗ {c}@{math.degrees(droll)*s:.2f}° j{j+1}={q[j]:+.3f} "
                          "限位余量不足", file=sys.stderr)
                    return 1
            fkf = fk(motion, c, q)
            if float(np.linalg.norm(fkf[0:3] - pos0)) > POS_TOL:
                print(f"✗ {c}@{math.degrees(droll)*s:.2f}° 位置漂移 "
                      f"{np.linalg.norm(fkf[0:3]-pos0)*1000:.1f}mm",
                      file=sys.stderr)
                return 1
            rows.append(q)
            q_prev = q
        plan[c] = rows

    if all(not v for v in plan.values()):
        print("双爪均已贴平（滚转 <0.1°），无需动作。")
        return 0
    n_max = max(len(v) for v in plan.values())
    table = []
    for k in range(n_max):
        row = []
        for c in CHAINS:
            q = plan[c][min(k, len(plan[c]) - 1)] if plan[c] else \
                np.array(robot.get_joint_positions(
                    joint_names=[f"{c}_joint{i}" for i in range(1, 8)]),
                    dtype=float)
            row.append(q)
        table.append(np.concatenate([row[0], row[1]]))

    if dry_run:
        print(f"dry-run：{len(table)} 点 @30Hz（{len(table)*DT:.1f}s），不运动。")
        return 0
    if not yes:
        input(f"⚠ 双爪将绕各自开口轴滚转贴平（{len(table)*DT:.1f}s，位置冻结）。"
              "确认无遮挡、急停可及后回车…")
    for ctrl in ("right_arm_pvt_ctrl", "left_arm_pvt_ctrl"):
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
    print("贴平完成 ✓（位置冻结，开口轴未动）")
    return 0


def quat_to_R_local(q):
    x, y, z, w = q
    n = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def main():
    ap = argparse.ArgumentParser(description="双爪滚转贴平（绕开口轴，位置冻结）")
    ap.add_argument("--slope-deg", type=float, default=28.5,
                    help="料架斜面与水平面夹角 deg（默认 28.5，12-10 用户实测）")
    ap.add_argument("--normal-azim", type=float, default=0.0,
                    help="into-slope 法线方位角 deg（默认 0=坡向沿 ±x）")
    ap.add_argument("--grip-mount", type=float, default=20.5,
                    help="新爪安装角 deg（12-10 实测 20.5；0=旧爪行为）")
    ap.add_argument("--deg-speed", type=float, default=DEG_SPEED,
                    help="滚转角速度 deg/s（默认 8，12-18 从 20 放慢）")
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
        return run(robot, motion, slope_deg=args.slope_deg,
                   normal_azim=args.normal_azim, grip_mount=args.grip_mount,
                   deg_speed=args.deg_speed, yes=args.yes, dry_run=args.dry_run)
    finally:
        robot.request_shutdown()
        robot.wait_for_shutdown()
        robot.destroy()


if __name__ == "__main__":
    raise SystemExit(main())
