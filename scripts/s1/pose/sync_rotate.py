"""第二步·同步转身（2026-12-01）：双臂协同像"双手持棍"一样绕竖轴做
刚体旋转——两末端相对位姿（间距/方向/相对姿态）全程严格不变，左臂向
前、右臂向后各沿弧线走一段，把两末端连线转到纯横向（θ→90°）。

效果：两末端 x 对齐 → 同落在标准 yz 平面（用户要求的"标准 yoz 平面"）；
两爪朝向随刚体旋转同步带着走——若此前朝向已 ⊥ 连线（sync_level 跑过），
转完自动落到 yaw≈0° 纯正前。z 每爪严格不变（绕竖轴旋转不改任何点高度）。
刚体家族：件在手安全（间距/方向/相对姿态全不变，件零拧动）。
中点保持原位；对中（中点 y→0）用 center_arms 刚体平移收尾。

流程定位：step2_start 复位 → sync_level（仰角归零+朝向⊥连线）→
sync_rotate（本工具，连线转正）→ center_arms（中线对齐）。

用法（PYTHONPATH=/data/galbot/lib flash_pyrt311）：
  python sync_rotate.py --dry-run   # 打印转角/两臂弧线/终态预测
  python sync_rotate.py             # 执行（回车确认）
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
    from align_level import ik_with_retry, read_ee
    from align_yaw import norm180, quat_mul, yaw_elev
    from retract_arms_sync import stream_table
except ImportError as e:
    raise SystemExit(f"依赖缺失（galbot_sdk 或同目录 align_level/align_yaw/retract_arms_sync）：{e}")

HZ = 30.0
POS_TOL = 0.002        # 位置误差判据 m
Z_TOL = 0.0015         # z 锁死判据 m
SPAN_TOL = 0.002       # 爪距形变守卫 m（IK 逐点噪声级，实测 1mm 触发过紧 12-01）
JOINT_STEP_CAP = 0.05
ANG_TOL = 0.2          # 度，已到位判据


def rot_z_xy(xy, center, ang):
    """水平点绕竖轴（过 center）旋转 ang rad，z 不变。"""
    rel = xy - center
    ca, sa = math.cos(ang), math.sin(ang)
    return np.array([center[0] + rel[0] * ca - rel[1] * sa,
                     center[1] + rel[0] * sa + rel[1] * ca])


def main():
    ap = argparse.ArgumentParser(description="双臂持棍式刚体转身（末端连线 θ→90°，相对位姿不变）")
    ap.add_argument("--samples", type=int, default=45, help="插值点数（默认 45=1.5s @30Hz）")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--yes", action="store_true")
    args = ap.parse_args()
    n = max(2, args.samples)

    robot, motion = GalbotRobot(), GalbotMotion()
    try:
        if not robot.init(set()) or not motion.init():
            print("✗ init 失败"); return 2
        time.sleep(1)

        ee = {c: read_ee(motion, c) for c in ("right_arm", "left_arm")}
        P_R, P_L = ee["right_arm"][0:3], ee["left_arm"][0:3]
        dxy = P_L[0:2] - P_R[0:2]
        if float(np.linalg.norm(dxy)) < 0.10:
            print("✗ 两末端距离过近，无法定义旋转", file=sys.stderr)
            return 3
        theta = math.degrees(math.atan2(float(dxy[1]), float(dxy[0])))
        delta = norm180(90.0 - theta)          # 装配体需绕竖轴旋转的角度
        span0 = float(np.linalg.norm(P_L - P_R))
        center = (P_R + P_L) / 2.0             # 旋转中心 = 两末端中点（保持原位）

        print(f"末端连线 θ={theta:+.2f}° → 90.00°（装配体绕竖轴旋转 {delta:+.2f}°，"
              f"中点保持 [{center[0]:+.4f}, {center[1]:+.4f}]）")
        yaws = {}
        for c in ("right_arm", "left_arm"):
            yaws[c], elev = yaw_elev(ee[c][3:7] / np.linalg.norm(ee[c][3:7]))
            fin_xy = rot_z_xy(ee[c][0:2], center[0:2], math.radians(delta))
            dx = (fin_xy[0] - ee[c][0]) * 1000
            dy = (fin_xy[1] - ee[c][1]) * 1000
            print(f"{c:9s} yaw={yaws[c]:+.2f}° → {norm180(yaws[c] + delta):+.2f}°（随刚体）  "
                  f"z={ee[c][2]:+.4f}（不变）  弧线位移 [{dx:+.1f}, {dy:+.1f}] mm → "
                  f"终位 [{fin_xy[0]:+.4f}, {fin_xy[1]:+.4f}]")
        print(f"约束：爪距 {span0*1000:.1f}mm 严格不变、相对姿态不变（件在手安全）、"
              f"z 每爪不变")

        if abs(delta) < ANG_TOL:
            print("已到位（<0.2°），无需动作。")
            return 0
        if args.dry_run:
            print(f"dry-run：不运动。方案={n} 点 @30Hz（{n/30:.1f}s）刚体插值，"
                  "双臂单流同步。")
            return 0
        if not args.yes:
            input(f"\n⚠ 双臂将像持棍一样同步转身 {abs(delta):.1f}°（左右臂一前一后沿弧线，"
                  "相对位姿不变）。确认无遮挡、急停可及后回车…")

        # 刚体插值：每拍同一旋转角作用两臂（位置绕中点竖轴 + 姿态绕竖轴）
        q0 = {c: ee[c][3:7] / np.linalg.norm(ee[c][3:7]) for c in ("right_arm", "left_arm")}
        q_prev, samples = {}, []
        pos_err_max = z_err_max = span_err_max = j_step_max = 0.0
        for i in range(1, n + 1):
            ang = math.radians(delta) * i / n
            row = []
            for c in ("right_arm", "left_arm"):
                xy = rot_z_xy(ee[c][0:2], center[0:2], ang)
                tgt = np.array([xy[0], xy[1], ee[c][2], 0.0, 0.0, 0.0, 1.0])
                qz = np.array([0.0, 0.0, math.sin(ang / 2), math.cos(ang / 2)])
                qt = quat_mul(qz, q0[c])
                tgt[3:7] = qt / np.linalg.norm(qt)
                q, errm = ik_with_retry(motion, c, tgt, q_prev.get(c))
                if q is None:
                    raise RuntimeError(f"{c}@{i}/{n} {errm}")
                if c in q_prev:
                    step = float(np.abs(q - q_prev[c]).max())
                    j_step_max = max(j_step_max, step)
                    if step > JOINT_STEP_CAP:
                        raise RuntimeError(f"解跳变 {c}@{i}/{n}: {step:.3f}rad")
                st2, fk = motion.forward_kinematics(
                    f"{c}_end_effector_mount_link", "base_link", {c: q.tolist()})
                if st2 != gm.MotionStatus.SUCCESS:
                    raise RuntimeError(f"FK 失败 {c}@{i}/{n}")
                fkv = np.array(fk, dtype=float)
                ze = abs(fkv[2] - ee[c][2])
                z_err_max = max(z_err_max, ze)
                if ze > Z_TOL:
                    raise RuntimeError(f"z 位移超差 {c}@{i}/{n}: {ze*1000:.1f}mm")
                spane = abs(float(np.linalg.norm(fkv[0:3] - ee[("left_arm" if c == "right_arm"
                                                                 else "right_arm")][0:3])) - span0)
                span_err_max = max(span_err_max, spane)
                if spane > SPAN_TOL:
                    raise RuntimeError(f"爪距形变 {c}@{i}/{n}: {spane*1000:.1f}mm")
                pe = float(np.linalg.norm(fkv[0:3] - tgt[0:3]))
                pos_err_max = max(pos_err_max, pe)
                if pe > POS_TOL:
                    raise RuntimeError(f"位置误差 {c}@{i}/{n}: {pe*1000:.1f}mm")
                q_prev[c] = q
                row.append(q)
            samples.append(np.concatenate([row[0], row[1]]))   # 右7 + 左7

        print(f"规划完成：{n} 点 @30Hz（{n/30:.1f}s）  z 误差峰值 {z_err_max*1000:.2f}mm  "
              f"爪距形变峰值 {span_err_max*1000:.2f}mm  位置误差峰值 {pos_err_max*1000:.2f}mm  "
              f"关节步峰值 {j_step_max*1000:.1f}mrad")

        for c in ("right_arm", "left_arm"):
            st_a = robot.acquire_controller(f"{c}_pvt_ctrl")
            st_s = robot.start_controller(c)
            print(f"[ctrl] {c}: acquire={st_a} start={st_s}")
            if st_s != gm.ControlStatus.SUCCESS:
                print(f"✗ {c} start 失败，中止（可跑 mission/probe_ctrl_state.py 诊断）",
                      file=sys.stderr)
                return 6

        print("下发中…")
        rc = stream_table(robot, samples, 1.0 / HZ)
        if rc:
            return rc
        time.sleep(0.5)

        fin = {c: read_ee(motion, c) for c in ("right_arm", "left_arm")}
        fR, fL = fin["right_arm"][0:3], fin["left_arm"][0:3]
        span1 = float(np.linalg.norm(fL - fR))
        print("\n完成：")
        for c in ("right_arm", "left_arm"):
            fyaw, felev = yaw_elev(fin[c][3:7] / np.linalg.norm(fin[c][3:7]))
            dz = (fin[c][2] - ee[c][2]) * 1000
            print(f"  {c:9s} yaw→{fyaw:+.2f}°  仰角 {felev:+.2f}°  "
                  f"pos [{', '.join(f'{v:+.4f}' for v in fin[c][0:3])}]  z 漂移 {dz:+.2f}mm")
        dx_fin = (fR[0] - fL[0]) * 1000
        print(f"  两末端 x 差 → {dx_fin:+.2f} mm（|x差|<3mm ⇒ 同一标准 yz 平面）  "
              f"爪距 {span0*1000:.1f} → {span1*1000:.1f} mm（形变 "
              f"{(span1-span0)*1000:+.2f}）")
        return 0 if abs(dx_fin) <= 3 and abs(span1 - span0) <= 0.002 else 5
    except KeyboardInterrupt:
        print("\n已中断", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"同步转身失败：{exc}", file=sys.stderr)
        return 1
    finally:
        robot.request_shutdown()
        robot.wait_for_shutdown()
        robot.destroy()


if __name__ == "__main__":
    raise SystemExit(main())
