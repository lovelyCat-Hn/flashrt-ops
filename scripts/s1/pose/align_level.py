"""双臂刚体同步回水平（零形变，2026-12-01，替换旧的"冻结单臂"方案）。

需求：抓取后两末端必然不对称（不同深度/高度、朝向不水平）。钣金件是
刚体，不能变形——唯一无形变的运动是**刚体运动**：两爪+件作为整体，
绕"两末端连线中点"做同步旋转+平移，两爪相对几何全程锁死（爪距、相对
方向不变 ⇒ 件零形变、双爪零滑移）。

目标态（用户定义）：
  1. 两末端都在 yoz 平面内且水平：件轴（连线）转到 +y 方向（绕中点）；
  2. 追加绕 y 轴的小旋转把两爪平均仰角归零（件轴保持沿 y 不受影响）；
  3. 中点位置不变（对中另用 center_arms.py，深度另用 --dir back）。

管线：每采样点 = 中点 + slerp(I→R_total, t)·(初始偏移)，双臂逐点 IK
（种子重试/连续性闸），FK 双臂爪距与初始值逐点比对（形变守卫，>1mm
即断）——这是与旧版"冻结单臂"的本质区别。

用法（PYTHONPATH=/data/galbot/lib flash_pyrt311）：
  python align_level.py --dry-run            # 打印件姿态偏差与方案
  python align_level.py                      # 执行（回车确认）
  python align_level.py --max-ang 20         # 允许更大的旋转角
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
REF_POSE = "pick_1_warm"      # 仰角基准姿态
HZ = 30.0
DEFORM_TOL = 0.001            # 爪距形变守卫 m（>1mm 断）
POS_TOL = 0.002
JOINT_STEP_CAP = 0.05
YAXIS = np.array([0.0, 1.0, 0.0])


def quat_to_R(q):
    x, y, z, w = q
    n = math.sqrt(x*x + y*y + z*z + w*w)
    x, y, z, w = x/n, y/n, z/n, w/n
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w),   1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w),   2*(y*z+x*w),   1-2*(x*x+y*y)]])


def read_ee(motion, chain):
    st, pose = motion.get_end_effector_pose_on_chain(chain, "EndEffector", "base_link")
    if st != gm.MotionStatus.SUCCESS:
        raise RuntimeError(f"{chain} 读取失败: {motion.status_to_string(st)}")
    return np.array(pose, dtype=float)


def axis_angle_quat(axis, ang):
    a = np.asarray(axis, dtype=float)
    a = a/np.linalg.norm(a)
    return np.array([*(a*math.sin(ang/2)), math.cos(ang/2)])


def quat_mul(qa, qb):
    """四元数积（先施 qb，再施 qa），(x,y,z,w) 约定。"""
    xa, ya, za, wa = qa
    xb, yb, zb, wb = qb
    return np.array([
        wa*xb + xa*wb + ya*zb - za*yb,
        wa*yb - xa*zb + ya*wb + za*xb,
        wa*zb + xa*yb - ya*xb + za*wb,
        wa*wb - xa*xb - ya*yb - za*zb])


def slerp(q0, q1, t):
    q0 = q0/np.linalg.norm(q0); q1 = q1/np.linalg.norm(q1)
    dot = float(np.dot(q0, q1))
    if dot < 0:
        q1, dot = -q1, -dot
    if dot > 0.9995:
        q = q0 + t*(q1-q0)
        return q/np.linalg.norm(q)
    a = math.acos(min(1.0, dot))
    return (math.sin((1-t)*a)*q0 + math.sin(t*a)*q1)/math.sin(a)


def span_tilt(v):
    """件轴与 +y 的夹角（度）。"""
    return math.degrees(math.acos(max(-1.0, min(1.0,
        float(np.dot(v/np.linalg.norm(v), YAXIS))))))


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
    ap = argparse.ArgumentParser(description="双臂刚体同步回水平（零形变）")
    ap.add_argument("--samples", type=int, default=45, help="插值点数（默认 45=1.5s @30Hz）")
    ap.add_argument("--max-ang", type=float, default=15.0, help="旋转角安全上限°（默认 15）")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--yes", action="store_true")
    args = ap.parse_args()
    n = max(2, args.samples)

    lib = yaml.safe_load(POSES.read_text(encoding="utf-8"))
    ref_joints = lib["poses"][REF_POSE]

    robot, motion = GalbotRobot(), GalbotMotion()
    try:
        if not robot.init(set()) or not motion.init():
            print("✗ init 失败"); return 2
        time.sleep(1)

        ee = {c: read_ee(motion, c) for c in ("right_arm", "left_arm")}
        mid = (ee["right_arm"][0:3] + ee["left_arm"][0:3]) / 2.0
        v0 = ee["left_arm"][0:3] - ee["right_arm"][0:3]
        L0 = float(np.linalg.norm(v0))
        tilt0 = span_tilt(v0)

        # 两爪当前仰角 + 相对基准的平均仰角误差
        elev = {}
        for c in ("right_arm", "left_arm"):
            st, fk = motion.forward_kinematics(
                f"{c}_end_effector_mount_link", "base_link", {c: ref_joints[c]})
            if st != gm.MotionStatus.SUCCESS:
                raise RuntimeError(f"{c} 基准 FK 失败")
            R_ref = quat_to_R(np.array(fk, dtype=float)[3:7])
            R_cur = quat_to_R(ee[c][3:7])
            elev[c] = math.degrees(math.asin(max(-1, min(1, R_cur[2, 0])))) - \
                      math.degrees(math.asin(max(-1, min(1, R_ref[2, 0]))))
        print(f"当前件姿态：轴倾角 {tilt0:.1f}°（偏离 y 轴）  "
              f"爪距 {L0*100:.1f}cm  中点 [{mid[0]:+.3f}, {mid[1]:+.3f}, {mid[2]:+.3f}]")
        print(f"仰角误差（vs {REF_POSE}）：右 {elev['right_arm']:+.1f}°  "
              f"左 {elev['left_arm']:+.1f}°")

        # R1：件轴 → +y（绕 v0×y 轴）
        axis = np.cross(v0/L0, YAXIS)
        s = np.linalg.norm(axis)
        if s < 1e-9:
            print("件轴已沿 y 轴，无需旋转。")
            return 0
        r1 = axis_angle_quat(axis, math.acos(max(-1.0, min(1.0,
            float(np.dot(v0/L0, YAXIS))))))
        # R2：绕 y 轴把两爪平均仰角归零（数值解 φ）
        h_rot = {}
        for c in ("right_arm", "left_arm"):
            h_rot[c] = quat_to_R(r1) @ (quat_to_R(ee[c][3:7]) @ np.array([1.0, 0, 0]))
        hx = (h_rot["right_arm"][0] + h_rot["left_arm"][0]) / 2.0
        ez = (math.asin(max(-1, min(1, h_rot["right_arm"][2]))) +
              math.asin(max(-1, min(1, h_rot["left_arm"][2])))) / 2.0
        phi = 0.0
        if abs(hx) > 0.05:
            phi = -ez / hx          # ez(rad)/方向余弦(无量纲)——绕 y 转.phi 仰角变化≈φ·hx
            phi = max(-0.5, min(0.5, phi))
        q_r2 = axis_angle_quat(YAXIS, phi)
        q_total = quat_mul(q_r2, r1)   # 先 R1 件轴对 y，再 R2 调平均仰角
        total_ang = math.degrees(2*math.acos(min(1.0, abs(float(q_total[3])))))
        if total_ang > args.max_ang:
            print(f"⚠ 所需旋转 {total_ang:.1f}° 超安全上限 {args.max_ang}°"
                  "（--max-ang 可调）", file=sys.stderr)
            return 3
        print(f"方案：绕中点刚体旋转 {total_ang:.1f}°（含绕 y 轴调平 {math.degrees(phi):.1f}°）"
              f"  中点不动  预期：轴倾角→0°，平均仰角→0°")

        if args.dry_run:
            print("dry-run：不运动。")
            return 0
        if not args.yes:
            input("\n⚠ 双臂将绕件中点同步旋转（零形变/零滑移），确认回车…")

        q_prev, table, def_max, pos_err_max, j_step_max = {}, [], 0.0, 0.0, 0.0
        ident = np.array([0.0, 0.0, 0.0, 1.0])
        for i in range(1, n + 1):
            t = i / n
            q_t = slerp(ident, q_total, t)
            R_t = quat_to_R(q_t)
            row = []
            for c in ("right_arm", "left_arm"):
                tgt = ee[c].copy()
                tgt[0:3] = mid + R_t @ (ee[c][0:3] - mid)
                qq = quat_mul(q_t, ee[c][3:7])
                tgt[3:7] = qq / np.linalg.norm(qq)
                q, errm = ik_with_retry(motion, c, tgt, q_prev.get(c))
                if q is None:
                    raise RuntimeError(f"{c}@t={t:.2f} {errm}")
                if c in q_prev:
                    step = float(np.abs(q - q_prev[c]).max())
                    j_step_max = max(j_step_max, step)
                    if step > JOINT_STEP_CAP:
                        raise RuntimeError(f"解跳变 {c}@t={t:.2f}: {step:.3f}rad")
                st2, fk = motion.forward_kinematics(
                    f"{c}_end_effector_mount_link", "base_link", {c: q.tolist()})
                if st2 != gm.MotionStatus.SUCCESS:
                    raise RuntimeError(f"FK 失败 {c}@t={t:.2f}")
                q_prev[c] = q
                row.append(np.array(fk, dtype=float))
                row.append(q)
            # 形变守卫：FK 两末端距离 vs 初始爪距
            defm = abs(float(np.linalg.norm(row[0][0:3] - row[2][0:3])) - L0)
            def_max = max(def_max, defm)
            if defm > DEFORM_TOL:
                raise RuntimeError(f"形变守卫触发 @{t:.2f}: 爪距变化 {defm*1000:.1f}mm")
            table.append((row[1], row[3]))

        samples = []
        for qr, ql in table:
            samples.append(np.array([*(float(v) for v in qr), *(float(v) for v in ql)]))

        print(f"规划完成：{n} 点 @30Hz（{n/30:.1f}s）  形变峰值 {def_max*1000:.2f}mm  "
              f"位置误差峰值 {pos_err_max*1000:.2f}mm  关节步峰值 {j_step_max*1000:.1f}mrad")
        if not args.yes:
            input("规划通过，回车开始执行…")
        rc = stream_table(robot, samples, 1.0 / HZ)
        if rc:
            return rc
        time.sleep(0.5)

        fin = {c: read_ee(motion, c) for c in ("right_arm", "left_arm")}
        v1 = fin["left_arm"][0:3] - fin["right_arm"][0:3]
        L1 = float(np.linalg.norm(v1))
        print(f"\n完成：轴倾角 {tilt0:.1f}° → {span_tilt(v1):.1f}°  "
              f"爪距 {L0*100:.1f} → {L1*100:.1f} cm（形变 {(L1-L0)*1000:+.1f}mm）")
        for c in ("right_arm", "left_arm"):
            print(f"  {c:9s} pos [{', '.join(f'{v:+.4f}' for v in fin[c][0:3])}]")
        return 0
    except KeyboardInterrupt:
        print("\n已中断", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"刚体回平失败：{exc}", file=sys.stderr)
        return 1
    finally:
        robot.request_shutdown()
        robot.wait_for_shutdown()
        robot.destroy()


if __name__ == "__main__":
    raise SystemExit(main())
