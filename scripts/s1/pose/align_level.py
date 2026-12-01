"""单臂对平：固定较水平的爪，另一臂平移+随动到 yoz 对齐位（2026-12-01）。

目标态（用户定义）：两末端 x 相等、z 相等（同在 yoz 平面且水平），
y 各保持自己的跨度（连线沿 y 轴躺平）；爪朝向水平（仰角≈0）。

策略（用户指示）：固定"与水平基准仰角误差最小"的爪（位置+姿态冻结），
动臂直线移动到 (x_固定, y_自己, z_固定)，姿态按件体旋转跟随（slerp
R(v0→v1)·q_cur）——滑移集中在动臂爪的抓取边（~5° 级）。

用法（PYTHONPATH=/data/galbot/lib flash_pyrt311）：
  python align_level.py --dry-run            # 只打印基准选择/移动量/方案
  python align_level.py                      # 执行（回车确认）
  python align_level.py --fix right          # 手动指定固定臂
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
REF_POSE = "pick_1_warm"      # 水平基准姿态（仰角参考）
HZ = 30.0
POS_TOL = 0.002
Y_TOL = 0.001                 # y（跨度）锁死判据
JOINT_STEP_CAP = 0.05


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


def rot_between(v0, v1):
    """单位向量 v0→v1 的最小旋转四元数（x,y,z,w）。"""
    v0 = v0/np.linalg.norm(v0); v1 = v1/np.linalg.norm(v1)
    c = float(np.dot(v0, v1))
    axis = np.cross(v0, v1)
    s = np.linalg.norm(axis)
    if s < 1e-9:
        return np.array([0.0, 0.0, 0.0, 1.0])
    axis /= s
    ang = math.acos(max(-1.0, min(1.0, c)))
    return np.array([*(axis*math.sin(ang/2)), math.cos(ang/2)])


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


def elevation_error(motion, chain, q_cur, ref_joints):
    st, fk = motion.forward_kinematics(
        f"{chain}_end_effector_mount_link", "base_link", {chain: ref_joints})
    if st != gm.MotionStatus.SUCCESS:
        return None
    q_ref = np.array(fk, dtype=float)[3:7]
    R_ref = quat_to_R(q_ref)
    R_cur = quat_to_R(q_cur)
    return abs(math.degrees(math.asin(max(-1, min(1, R_ref[2,0])))) -
               math.degrees(math.asin(max(-1, min(1, R_cur[2,0])))))


def main():
    ap = argparse.ArgumentParser(description="固定较水平的爪，另一臂对齐到 yoz 平面")
    ap.add_argument("--fix", choices=["right_arm", "left_arm"], default=None,
                    help="手动指定固定臂（默认自动选仰角误差最小者）")
    ap.add_argument("--samples", type=int, default=45, help="插值点数（默认 45=1.5s @30Hz）")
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
        err = {}
        for c in ("right_arm", "left_arm"):
            e = elevation_error(motion, c, ee[c][3:7], ref_joints[c])
            err[c] = e if e is not None else 999.0
            print(f"{c:9s} 仰角误差（vs {REF_POSE}）= {e:.1f}°  "
                  f"pos [{', '.join(f'{v:+.4f}' for v in ee[c][0:3])}]")

        fixed = args.fix or min(err, key=err.get)
        moving = "left_arm" if fixed == "right_arm" else "right_arm"
        print(f"\n固定臂 = {fixed}（误差 {err[fixed]:.1f}°，位置姿态全程冻结）")
        print(f"动臂   = {moving}（滑移集中在该侧爪的抓取边）")

        v0 = ee[moving][0:3] - ee[fixed][0:3]
        span = float(abs(v0[1]))
        target = np.array([ee[fixed][0], ee[moving][1], ee[fixed][2]])
        delta = target - ee[moving][0:3]
        v1 = np.array([0.0, v0[1], 0.0])
        q_rot = rot_between(v0, v1)
        ang = math.degrees(2*math.acos(min(1.0, float(np.linalg.norm(q_rot)))))
        print(f"动臂位移 = [{delta[0]*100:+.1f}, {delta[1]*100:+.1f}, {delta[2]*100:+.1f}] cm"
              f"（y 锁死）  件旋转 ≈ {ang:.1f}°")

        if args.dry_run:
            print("dry-run：不运动。")
            return 0
        if not args.yes:
            input(f"\n⚠ {moving} 将移动 {np.linalg.norm(delta)*100:.1f}cm（位置锁 x/z 对齐、"
                  f"y 不变），腕部随件旋转 ~{ang:.0f}°。确认后回车…")

        q_prev, table, pos_err_max, y_err_max, j_step_max = {}, [], 0.0, 0.0, 0.0
        for i in range(1, n + 1):
            t = i / n
            tgt = ee[moving].copy()
            tgt[0] = ee[moving][0] + delta[0] * t
            tgt[1] = ee[moving][1]              # y 锁死
            tgt[2] = ee[moving][2] + delta[2] * t
            q_i = slerp(ee[moving][3:7], q_rot @ ee[moving][3:7], t)
            tgt[3:7] = q_i / np.linalg.norm(q_i)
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
                raise RuntimeError(f"FK 验证失败 {moving}@t={t:.2f}")
            fkv = np.array(fk, dtype=float)
            pe = float(np.linalg.norm(fkv[0:3] - tgt[0:3]))
            ye = abs(fkv[1] - tgt[1])
            pos_err_max = max(pos_err_max, pe)
            y_err_max = max(y_err_max, ye)
            if pe > POS_TOL or ye > Y_TOL:
                raise RuntimeError(f"位置超差 {moving}@t={t:.2f}: pos {pe*1000:.1f}mm / y {ye*1000:.1f}mm")
            q_prev[moving] = q
            table.append(q)
        # 固定臂 7 关节读一次（全程冻结）；组装 14 关节表（顺序：右7+左7）
        names_all = [f"right_arm_joint{i}" for i in range(1, 8)] + \
                    [f"left_arm_joint{i}" for i in range(1, 8)]
        allq = robot.get_joint_positions(joint_names=names_all)
        fixed_q = allq[7:] if fixed == "left_arm" else allq[:7]
        mv_part = [float(v) for v in table]
        if fixed == "right_arm":
            samples = [np.array([*mv, *fixed_q]) for mv in mv_part]
        else:
            samples = [np.array([*fixed_q, *mv]) for mv in mv_part]

        print(f"规划完成：{n} 点 @30Hz（{n/30:.1f}s）  位置误差峰值 {pos_err_max*1000:.2f}mm  "
              f"y 误差峰值 {y_err_max*1000:.2f}mm  关节步峰值 {j_step_max*1000:.1f}mrad")
        if not args.yes:
            input("规划通过，回车开始执行…")
        rc = stream_table(robot, samples, 1.0 / HZ)
        if rc:
            return rc
        time.sleep(0.5)

        fin = {c: read_ee(motion, c) for c in ("right_arm", "left_arm")}
        dx = abs(fin[moving][0] - fin[fixed][0]) * 1000
        dz = abs(fin[moving][2] - fin[fixed][2]) * 1000
        print(f"\n完成：两末端 x 差 {dx:.1f} mm / z 差 {dz:.1f} mm"
              f"（判据 ≤3mm ⇒ 连线沿 yoz 平面且水平）")
        for c in ("right_arm", "left_arm"):
            print(f"  {c:9s} pos [{', '.join(f'{v:+.4f}' for v in fin[c][0:3])}]")
        return 0 if dx <= 3 and dz <= 3 else 5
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
