"""第二步·同步摆平（2026-12-01）：两爪朝向各自原地转到水平（仰角→0），
末端位置与 z 全程锁死，双臂单流同步下发。

原理：两爪朝向仰角不同（异面）→ 各自仰角归零后 yaw 相同 + 仰角相同
= 3D 严格平行，平行线必共面 = "从异面摆到同一个面"。转的是腕部姿态，
不动任何高度（每爪 z 不变由位置锁死保证）。
对中（中线与机器人中线对齐）用 center_arms.py 刚体横移收尾，本工具不管。

用法（PYTHONPATH=/data/galbot/lib flash_pyrt311）：
  python sync_level.py --dry-run   # 打印两爪仰角与旋转方案
  python sync_level.py             # 执行（回车确认）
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
    from align_yaw import quat_mul, quat_to_R, yaw_elev
    from retract_arms_sync import stream_table
except ImportError as e:
    raise SystemExit(f"依赖缺失（galbot_sdk 或同目录 align_level/align_yaw/retract_arms_sync）：{e}")

HZ = 30.0
POS_TOL = 0.002        # 位置锁死判据 m
JOINT_STEP_CAP = 0.05
EPS_TOL = 0.2          # 仰角（度），小于此视为已水平


def min_rot_quat(d0, d1):
    """把单位向量 d0 转到 d1 的最小旋转四元数 (x,y,z,w)。"""
    c = float(np.dot(d0, d1))
    v = np.cross(d0, d1)
    if c < -1 + 1e-9:                      # 反向：绕任一垂直轴转 180°
        axis = np.array([1.0, 0, 0] if abs(d0[0]) < 0.9 else [0, 1.0, 0])
        axis = axis - axis.dot(d0) * d0
        axis = axis / np.linalg.norm(axis)
        return np.array([*axis, 0.0])
    s = math.sqrt(2.0 * (1.0 + c))
    return np.array([*(v / s), s / 2.0])


def heading_of(q):
    """姿态四元数的朝向轴 = 旋转矩阵第一列（R·[1,0,0]）。"""
    return quat_to_R(q)[:, 0]


def plan_arm(ee0, n):
    """单臂采样：仰角线性→0、yaw 不变的最小旋转。返回 (targets, yaw, elev)。"""
    P0 = ee0[0:3]
    q0 = ee0[3:7] / np.linalg.norm(ee0[3:7])
    yaw, elev = yaw_elev(q0)
    psi, eps0 = math.radians(yaw), math.radians(elev)
    d0 = np.array([math.cos(psi) * math.cos(eps0),
                   math.sin(psi) * math.cos(eps0),
                   math.sin(eps0)])
    tgts = []
    for i in range(1, n + 1):
        et = eps0 * (1.0 - i / n)
        d1 = np.array([math.cos(psi) * math.cos(et),
                       math.sin(psi) * math.cos(et),
                       math.sin(et)])
        q1 = quat_mul(min_rot_quat(d0, d1), q0)
        q1 = q1 / np.linalg.norm(q1)
        tgts.append(np.concatenate([P0, q1]))
    return tgts, yaw, elev


def main():
    ap = argparse.ArgumentParser(description="双爪朝向同步摆平（仰角→0，位置锁死）")
    ap.add_argument("--samples", type=int, default=30, help="插值点数（默认 30=1s @30Hz）")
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
        plans, yaws, elevs = {}, {}, {}
        for c in ("right_arm", "left_arm"):
            plans[c], yaws[c], elevs[c] = plan_arm(ee[c], n)
            print(f"{c:9s} yaw={yaws[c]:+.2f}°（保持）  仰角={elevs[c]:+.2f}° → 0.00°"
                  f"（原地转 {abs(elevs[c]):.2f}°）  "
                  f"pos [{', '.join(f'{v:+.4f}' for v in ee[c][0:3])}]")

        dL, dR = heading_of(ee["left_arm"][3:7]), heading_of(ee["right_arm"][3:7])
        mixed0 = abs(float(np.dot(np.cross(dL, dR),
                                  ee["left_arm"][0:3] - ee["right_arm"][0:3])))
        ang0 = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(dL, dR))))))
        print(f"\n现状：两朝向夹角 {ang0:.2f}°，共面残差 {mixed0:.4f}（异面）")

        if max(abs(elevs["right_arm"]), abs(elevs["left_arm"])) < EPS_TOL:
            print("已水平（<0.2°），无需动作。")
            return 0

        if args.dry_run:
            print(f"dry-run：不运动。方案={n} 点 @30Hz（{n/30:.1f}s），"
                  "双臂同步、位置与 z 全程锁死。")
            return 0
        if not args.yes:
            input(f"\n⚠ 双腕将同步转平（右 {abs(elevs['right_arm']):.1f}° / "
                  f"左 {abs(elevs['left_arm']):.1f}°，位置不动）。确认后回车…")

        q_prev, samples = {}, []
        pos_err_max, j_step_max = 0.0, 0.0
        for i in range(n):
            row = []
            for c in ("right_arm", "left_arm"):
                tgt = plans[c][i]
                q, errm = ik_with_retry(motion, c, tgt, q_prev.get(c))
                if q is None:
                    raise RuntimeError(f"{c}@{i+1}/{n} {errm}")
                if c in q_prev:
                    step = float(np.abs(q - q_prev[c]).max())
                    j_step_max = max(j_step_max, step)
                    if step > JOINT_STEP_CAP:
                        raise RuntimeError(f"解跳变 {c}@{i+1}/{n}: {step:.3f}rad")
                st2, fk = motion.forward_kinematics(
                    f"{c}_end_effector_mount_link", "base_link", {c: q.tolist()})
                if st2 != gm.MotionStatus.SUCCESS:
                    raise RuntimeError(f"FK 失败 {c}@{i+1}/{n}")
                pe = float(np.linalg.norm(np.array(fk, dtype=float)[0:3] - ee[c][0:3]))
                pos_err_max = max(pos_err_max, pe)
                if pe > POS_TOL:
                    raise RuntimeError(f"位置漂移 {c}@{i+1}/{n}: {pe*1000:.1f}mm")
                q_prev[c] = q
                row.append(q)
            samples.append(np.concatenate([row[0], row[1]]))   # 右7 + 左7

        print(f"规划完成：{n} 点 @30Hz（{n/30:.1f}s）  "
              f"位置误差峰值 {pos_err_max*1000:.2f}mm  关节步峰值 {j_step_max*1000:.1f}mrad")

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
        fL, fR = heading_of(fin["left_arm"][3:7]), heading_of(fin["right_arm"][3:7])
        mixed1 = abs(float(np.dot(np.cross(fL, fR),
                                  fin["left_arm"][0:3] - fin["right_arm"][0:3])))
        ang1 = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(fL, fR))))))
        print("\n完成：")
        for c in ("right_arm", "left_arm"):
            fe, _ = yaw_elev(fin[c][3:7])
            drift = float(np.linalg.norm(fin[c][0:3] - ee[c][0:3])) * 1000
            print(f"  {c:9s} 仰角 {fe:+.2f}°  位置漂移 {drift:.2f}mm")
        print(f"  两朝向夹角 {ang0:.2f}° → {ang1:.2f}°（≈0 = 平行）  "
              f"共面残差 {mixed0:.4f} → {mixed1:.4f}（≈0 = 同一面）")
        return 0
    except KeyboardInterrupt:
        print("\n已中断", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"同步摆平失败：{exc}", file=sys.stderr)
        return 1
    finally:
        robot.request_shutdown()
        robot.wait_for_shutdown()
        robot.destroy()


if __name__ == "__main__":
    raise SystemExit(main())
