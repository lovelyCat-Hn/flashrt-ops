"""双爪姿态调平到参考姿态（位置锁死，只转腕，2026-11-30）。

需求来源：pick_1_warm 准备时两爪对称、水平、朝前——作为"水平基准姿态"。
本工具把两爪从当前姿态 slerp 插值回参考姿态（默认取 poses.yaml 的
pick_1_warm），**末端位置全程锁死**（载物不动摇），双臂单流同步下发。

管线复用 retract_arms_sync（IK 逐点+种子重试+连续性检查 → 14 关节
共享时间轴单流）；新增 FK 位置误差检查（≤2mm，确保"只转不挪"）。

⚠ 会真实转动手腕——双爪夹着件时，件会跟随腕部做 ~10° 级别的小幅
旋转（沿各自抓取边），确认不会磕碰料架再执行。

用法（PYTHONPATH=/data/galbot/lib flash_pyrt311）：
  python level_arms.py --dry-run                 # 只算姿态差和方案
  python level_arms.py                           # 调平到 pick_1_warm 姿态
  python level_arms.py --ref pick_1_exit --tcp-speed 0.03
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
    from retract_arms_sync import read_ee, stream_table
except ImportError as e:
    raise SystemExit(f"依赖缺失（galbot_sdk 或同目录 retract_arms_sync）：{e}")

POSES = Path(__file__).resolve().parent / "poses.yaml"
DEFAULT_REF = "pick_1_warm"
HZ = 30.0
POS_TOL = 0.002       # 采样点 FK 位置误差容限 m（位置锁死判据）
JOINT_STEP_CAP = 0.05


def quat_to_mat(q):
    x, y, z, w = q
    n = math.sqrt(x*x + y*y + z*z + w*w)
    x, y, z, w = x/n, y/n, z/n, w/n
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w),   1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w),   2*(y*z+x*w),   1-2*(x*x+y*y)]])


def read_ee_quat(motion, chain):
    st, pose = motion.get_end_effector_pose_on_chain(chain, "EndEffector", "base_link")
    if st != gm.MotionStatus.SUCCESS:
        raise RuntimeError(f"{chain} 末端读取失败: {motion.status_to_string(st)}")
    return np.array(pose, dtype=float)


def slerp(q0, q1, t):
    q0 = q0 / np.linalg.norm(q0)
    q1 = q1 / np.linalg.norm(q1)
    dot = float(np.dot(q0, q1))
    if dot < 0:                       # 走短弧
        q1, dot = -q1, -dot
    if dot > 0.9995:
        q = q0 + t * (q1 - q0)
        return q / np.linalg.norm(q)
    a = math.acos(min(1.0, dot))
    return (math.sin((1-t)*a)*q0 + math.sin(t*a)*q1) / math.sin(a)


def ik_with_retry(motion, chain, tgt, seed):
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
        if seed is not None:
            step = float(np.abs(q - seed).max())
            if step > JOINT_STEP_CAP:
                last = f"解跳变 {step:.3f}rad（j{int(np.abs(q-seed).argmax())+1}）"
                continue
        return q, None
    return None, last


def main():
    ap = argparse.ArgumentParser(description="双爪姿态调平（位置锁死，只转腕）")
    ap.add_argument("--ref", default=DEFAULT_REF, help=f"参考姿态名（默认 {DEFAULT_REF}）")
    ap.add_argument("--samples", type=int, default=30, help="插值点数（默认 30=1s @30Hz）")
    ap.add_argument("--dry-run", action="store_true", help="只算姿态差和方案，不运动")
    ap.add_argument("--yes", action="store_true", help="跳过回车确认")
    args = ap.parse_args()
    n = max(2, args.samples)

    lib = yaml.safe_load(POSES.read_text(encoding="utf-8"))
    if args.ref not in lib["poses"]:
        print(f"参考姿态 {args.ref} 不在 {POSES}", file=sys.stderr)
        return 6
    ref_joints = lib["poses"][args.ref]

    robot, motion = GalbotRobot(), GalbotMotion()
    try:
        if not robot.init(set()) or not motion.init():
            print("✗ init 失败（robot 或 motion）"); return 2
        time.sleep(1)

        cur, ref_q, ang0 = {}, {}, {}
        print("== 基准姿态 ==")
        for c in ("right_arm", "left_arm"):
            st, fk = motion.forward_kinematics(
                f"{c}_end_effector_mount_link", "base_link",
                {c: ref_joints[c]})
            if st != gm.MotionStatus.SUCCESS:
                raise RuntimeError(f"{c} 基准 FK 失败")
            fk = np.array(fk, dtype=float)
            ref_q[c] = fk[3:7] / np.linalg.norm(fk[3:7])
            cur[c] = read_ee_quat(motion, c)
            d = math.degrees(2 * math.acos(min(1.0, abs(float(
                np.dot(cur[c][3:7] / np.linalg.norm(cur[c][3:7]), ref_q[c]))))))
            ang0[c] = d
            print(f"  {c:9s} 基准 x仰角/转角见 pose_lib show；当前姿态差 {d:.1f}°")

        if args.dry_run:
            print(f"dry-run：不运动。方案={n} 点 @30Hz（{n/30:.1f}s），"
                  "位置锁死，双臂同步 slerp 回基准姿态。")
            return 0
        if not args.yes:
            input(f"\n⚠ 双腕将同步转回 {args.ref} 姿态（各 {ang0['right_arm']:.0f}/"
                  f"{ang0['left_arm']:.0f}°，位置不动，件随腕小幅转动）。"
                  "确认无磕碰风险、急停可及后回车…")

        # 采样：位置锁死 + 姿态 slerp，逐点 IK
        q_prev, table, pos_err_max, j_step_max = {}, [], 0.0, 0.0
        for i in range(1, n + 1):
            t = i / n
            row = []
            for c in ("right_arm", "left_arm"):
                tgt = cur[c].copy()
                tgt[3:7] = slerp(cur[c][3:7], ref_q[c], t)
                q, err = ik_with_retry(motion, c, tgt, q_prev.get(c))
                if q is None:
                    raise RuntimeError(f"{c}@t={t:.2f} {err}")
                if c in q_prev:
                    step = float(np.abs(q - q_prev[c]).max())
                    j_step_max = max(j_step_max, step)
                    if step > JOINT_STEP_CAP:
                        raise RuntimeError(f"解跳变 {c}@t={t:.2f}：{step:.3f}rad")
                st2, fk = motion.forward_kinematics(
                    f"{c}_end_effector_mount_link", "base_link", {c: q.tolist()})
                if st2 != gm.MotionStatus.SUCCESS:
                    raise RuntimeError(f"FK 验证失败 {c}@t={t:.2f}")
                pe = float(np.linalg.norm(np.array(fk, dtype=float)[0:3] - cur[c][0:3]))
                pos_err_max = max(pos_err_max, pe)
                if pe > POS_TOL:
                    raise RuntimeError(f"位置漂移 {c}@t={t:.2f}: {pe*1000:.1f}mm > 2mm")
                q_prev[c] = q
                row.append(q)
            table.append(np.concatenate(row))

        print(f"规划完成：{n} 点 @30Hz（{n/30:.1f}s）  关节步峰值 {j_step_max*1000:.1f}mrad  "
              f"位置误差峰值 {pos_err_max*1000:.2f}mm")
        if not args.yes:
            input("规划通过，回车开始执行…")

        rc = stream_table(robot, table, 1.0 / 30.0)
        if rc:
            return rc
        time.sleep(0.5)

        print("\n完成。姿态残差：")
        for c in ("right_arm", "left_arm"):
            fin = read_ee_quat(motion, c)
            d = math.degrees(2 * math.acos(min(1.0, abs(float(
                np.dot(fin[3:7] / np.linalg.norm(fin[3:7]), ref_q[c]))))))
            print(f"  {c:9s} 与基准姿态差 {d:.2f}°  "
                  f"位置 [{fin[0]:+.3f}, {fin[1]:+.3f}, {fin[2]:+.3f}]")
        return 0
    except KeyboardInterrupt:
        print("\n已中断", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"调平失败：{exc}", file=sys.stderr)
        return 1
    finally:
        robot.request_shutdown()
        robot.wait_for_shutdown()
        robot.destroy()


if __name__ == "__main__":
    raise SystemExit(main())
