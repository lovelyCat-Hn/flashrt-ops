"""单臂对平（竖轴旋转版，2026-12-01）：固定误差最小的爪，偏差爪绕
"固定爪竖直轴"做水平面内旋转，使两末端 x 对齐（同在 yoz 平面）。

硬约束（用户定义）：
  - 参考臂位置+姿态全程冻结（零指令）；
  - 全程 z 方向零位移（件高度不变）；
  - 动臂只在 xoy 平面内转动/移动（水平圆弧跟随），姿态随转 yaw。
零形变由构造保证：绕竖轴的旋转保持所有水平/3D 距离不变（仍逐点守卫）。

用法（PYTHONPATH=/data/galbot/lib flash_pyrt311）：
  python align_level.py --dry-run         # 打印基准选择/转角/方案
  python align_level.py                   # 执行（回车确认）
  python align_level.py --fix right_arm   # 手动指定固定臂
"""
from __future__ import annotations

import argparse
import math
import sys
import time

import numpy as np
import yaml
from pathlib import Path

try:
    import galbot_sdk.s1 as gm
    from galbot_sdk.s1 import GalbotMotion, GalbotRobot
    sys.path.insert(0, __file__.rsplit("/", 1)[0])
    from retract_arms_sync import stream_table
except ImportError as e:
    raise SystemExit(f"依赖缺失（galbot_sdk 或同目录 retract_arms_sync）：{e}")

POSES = Path(__file__).resolve().parent / "poses.yaml"
REF_POSE = "pick_1_warm"
HZ = 30.0
Z_TOL = 0.001          # 动臂 z 锁死判据 m
SPAN_TOL = 0.001       # 爪距形变守卫 m
POS_TOL = 0.002
JOINT_STEP_CAP = 0.05


def read_ee(motion, chain):
    st, pose = motion.get_end_effector_pose_on_chain(chain, "EndEffector", "base_link")
    if st != gm.MotionStatus.SUCCESS:
        raise RuntimeError(f"{chain} 读取失败: {motion.status_to_string(st)}")
    return np.array(pose, dtype=float)


def quat_to_R(q):
    x, y, z, w = q
    n = math.sqrt(x*x + y*y + z*z + w*w)
    x, y, z, w = x/n, y/n, z/n, w/n
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w),   1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w),   2*(y*z+x*w),   1-2*(x*x+y*y)]])


def ik_with_retry(motion, chain, tgt, seed, check_step=True):
    # check_step=False：跳变的解原样返回，由调用方二分细化（sync_turn 用）
    last = None
    for _ in range(3):
        st, sol = motion.inverse_kinematics(
            tgt.tolist(), [chain], target_frame="EndEffector",
            reference_frame="base_link",
            initial_joint_positions={chain: seed} if seed is not None else {},
            enable_collision_check=True)
        if st != gm.MotionStatus.SUCCESS:
            last = f"IK 失败: {motion.status_to_string(st)}"
            continue
        q = np.array(sol[chain], dtype=float)
        if check_step and seed is not None:
            step = float(np.abs(q - seed).max())
            if step > JOINT_STEP_CAP:
                last = f"解跳变 {step:.3f}rad（j{int(np.abs(q-seed).argmax())+1}）"
                continue
        return q, None
    return None, last


def elevation_error(motion, chain, q_cur, ref_joints):
    st, fk = motion.forward_kinematics(
        f"{chain}_end_effector_mount_link", "base_link", {chain: ref_joints})
    if st != gm.MotionStatus.SUCCESS:
        return 999.0
    R_ref = quat_to_R(np.array(fk, dtype=float)[3:7])
    R_cur = quat_to_R(q_cur)
    return abs(math.degrees(math.asin(max(-1, min(1, R_ref[2, 0])))) -
               math.degrees(math.asin(max(-1, min(1, R_cur[2, 0])))))


def main():
    ap = argparse.ArgumentParser(description="固定较水平爪，偏差爪绕竖轴水平旋转对平")
    ap.add_argument("--fix", choices=["right_arm", "left_arm"], default=None,
                    help="手动指定固定臂（默认自动选仰角误差最小者）")
    ap.add_argument("--samples", type=int, default=45, help="插值点数（默认 45=1.5s @30Hz）")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--yes", action="store_true")
    args = ap.parse_args()
    n = max(2, args.samples)

    ref_joints = yaml.safe_load(POSES.read_text(encoding="utf-8"))["poses"][REF_POSE]

    robot, motion = GalbotRobot(), GalbotMotion()
    try:
        if not robot.init(set()) or not motion.init():
            print("✗ init 失败"); return 2
        time.sleep(1)

        ee = {c: read_ee(motion, c) for c in ("right_arm", "left_arm")}
        err = {c: elevation_error(motion, c, ee[c][3:7], ref_joints[c])
               for c in ("right_arm", "left_arm")}
        for c in ("right_arm", "left_arm"):
            print(f"{c:9s} 仰角误差（vs {REF_POSE}）= {err[c]:.1f}°  "
                  f"pos [{', '.join(f'{v:+.4f}' for v in ee[c][0:3])}]")

        fixed = args.fix or min(err, key=err.get)
        moving = "left_arm" if fixed == "right_arm" else "right_arm"
        P_f, P_m = ee[fixed], ee[moving]
        dx, dy = P_m[0] - P_f[0], P_m[1] - P_f[1]
        # 带符号小角（atan 非 atan2）：连线在 ±y 侧都要给出小修正角
        if abs(dy) < 0.05:
            print(f"✗ 两末端 y 跨度 {dy*100:.1f}cm 过小，无法定义对平", file=sys.stderr)
            return 3
        delta_deg = math.degrees(math.atan(dx / dy))
        if abs(delta_deg) > 30:
            print(f"✗ 所需旋转 {delta_deg:+.1f}° 过大（偏移以 x 为主？），拒绝执行",
                  file=sys.stderr)
            return 3
        print(f"\n固定臂 = {fixed}（仰角误差 {err[fixed]:.1f}°，全程冻结）")
        print(f"动臂   = {moving}  水平偏移 dx={dx*100:+.1f}cm / dy={dy*100:+.1f}cm"
              f"  → 绕固定爪竖轴旋转 {delta_deg:+.1f}°")
        print(f"约束：动臂 z 全程 {P_m[2]:+.4f} m 不变（零 z 位移），爪距不变")

        if args.dry_run:
            print("dry-run：不运动。")
            return 0
        if not args.yes:
            input(f"\n⚠ {moving} 将沿水平圆弧绕 {fixed} 旋转 {abs(delta_deg):.1f}°。"
                  "确认后回车…")

        # 采样：动臂绕固定爪竖轴旋转（z 恒定），姿态随转 yaw；固定臂冻结
        names_all = [f"right_arm_joint{i}" for i in range(1, 8)] + \
                    [f"left_arm_joint{i}" for i in range(1, 8)]
        allq = robot.get_joint_positions(joint_names=names_all)
        fixed_q = allq[7:] if fixed == "left_arm" else allq[:7]

        q_prev, samples = {}, []
        z_err_max = span_err_max = pos_err_max = j_step_max = 0.0
        span0 = float(np.linalg.norm(P_m[0:3] - P_f[0:3]))
        for i in range(1, n + 1):
            t = i / n
            ang = math.radians(delta_deg) * t
            ca, sa = math.cos(ang), math.sin(ang)
            ox = dx * ca - dy * sa
            oy = dx * sa + dy * ca
            tgt = np.array([P_f[0] + ox, P_f[1] + oy, P_m[2], 0.0, 0.0, 0.0, 1.0])
            # 动臂姿态 = yaw(rot)·当前姿态（由旋转矩阵组回四元数）
            Rz = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]])
            M = Rz @ quat_to_R(P_m[3:7])
            tr = M[0, 0] + M[1, 1] + M[2, 2]
            if tr > 0:
                s = math.sqrt(tr + 1.0) * 2
                qw, qx, qy, qz = 0.25*s, (M[2,1]-M[1,2])/s, (M[0,2]-M[2,0])/s, (M[1,0]-M[0,1])/s
            elif M[0, 0] >= M[1, 1] and M[0, 0] >= M[2, 2]:
                s = math.sqrt(1.0 + M[0,0] - M[1,1] - M[2,2]) * 2
                qw, qx, qy, qz = (M[2,1]-M[1,2])/s, 0.25*s, (M[0,1]+M[1,0])/s, (M[0,2]+M[2,0])/s
            elif M[1, 1] >= M[2, 2]:
                s = math.sqrt(1.0 + M[1,1] - M[0,0] - M[2,2]) * 2
                qw, qx, qy, qz = (M[0,2]-M[2,0])/s, (M[0,1]+M[1,0])/s, 0.25*s, (M[1,2]+M[2,1])/s
            else:
                s = math.sqrt(1.0 + M[2,2] - M[0,0] - M[1,1]) * 2
                qw, qx, qy, qz = (M[1,0]-M[0,1])/s, (M[0,2]+M[2,0])/s, (M[1,2]+M[2,1])/s, 0.25*s
            tgt[3:7] = [qx, qy, qz, qw]

            q, errm = ik_with_retry(motion, moving, tgt, q_prev.get(moving))
            if q is None:
                raise RuntimeError(f"{moving}@t={t:.2f} {errm}")
            if moving in q_prev:
                step = float(np.abs(q - q_prev[moving]).max())
                j_step_max = max(j_step_max, step)
                if step > JOINT_STEP_CAP:
                    raise RuntimeError(f"解跳变 {moving}@t={t:.2f}: {step:.3f}rad")
            st2, fk = motion.forward_kinematics(
                f"{moving}_end_effector_mount_link", "base_link", {moving: q.tolist()})
            if st2 != gm.MotionStatus.SUCCESS:
                raise RuntimeError(f"FK 失败 {moving}@t={t:.2f}")
            fkv = np.array(fk, dtype=float)
            ze = abs(fkv[2] - P_m[2])
            spane = abs(float(np.linalg.norm(fkv[0:3] - P_f[0:3])) - span0)
            z_err_max = max(z_err_max, ze)
            span_err_max = max(span_err_max, spane)
            if ze > Z_TOL:
                raise RuntimeError(f"z 位移超差 {moving}@t={t:.2f}: {ze*1000:.1f}mm")
            if spane > SPAN_TOL:
                raise RuntimeError(f"爪距形变 {moving}@t={t:.2f}: {spane*1000:.1f}mm")
            pe = float(np.linalg.norm(fkv[0:3] - tgt[0:3]))
            pos_err_max = max(pos_err_max, pe)
            q_prev[moving] = q
            if moving == "right_arm":
                samples.append(np.array([*(float(v) for v in q), *(float(v) for v in fixed_q)]))
            else:
                samples.append(np.array([*(float(v) for v in fixed_q), *(float(v) for v in q)]))

        print(f"规划完成：{n} 点 @30Hz（{n/30:.1f}s）  z 误差峰值 {z_err_max*1000:.2f}mm  "
              f"爪距形变峰值 {span_err_max*1000:.2f}mm  位置误差峰值 {pos_err_max*1000:.2f}mm  "
              f"关节步峰值 {j_step_max*1000:.1f}mrad")
        if not args.yes:
            input("规划通过，回车开始执行…")
        rc = stream_table(robot, samples, 1.0 / HZ)
        if rc:
            return rc
        time.sleep(0.5)

        fin = {c: read_ee(motion, c) for c in ("right_arm", "left_arm")}
        dx_fin = abs(fin[moving][0] - fin[fixed][0]) * 1000
        z_move = (fin[moving][2] - P_m[2]) * 1000
        print(f"\n完成：两末端 x 差 {dx_fin:.1f} mm（判据 ≤3mm ⇒ yoz 对齐）  "
              f"动臂 z 位移 {z_move:+.2f} mm（约束 ≤1mm）")
        for c in ("right_arm", "left_arm"):
            print(f"  {c:9s} pos [{', '.join(f'{v:+.4f}' for v in fin[c][0:3])}]")
        return 0 if dx_fin <= 3 and abs(z_move) <= 1.5 else 5
    except KeyboardInterrupt:
        print("\n已中断", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"对平失败：{exc}", file=sys.stderr)
        return 1
    finally:
        robot.request_shutdown()
        robot.wait_for_shutdown()
        robot.destroy()


if __name__ == "__main__":
    raise SystemExit(main())
