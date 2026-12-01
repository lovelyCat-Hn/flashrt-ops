"""第二步·同步摆平（2026-12-01 定稿）：两爪朝向各自原地转到"⊥ 两末端连线"
方向且仰角归零——转完两朝向平行（同角度同步旋转），且两末端落在同一
⊥ 朝向平面内（末端共面，沿朝向无错位）。位置与 z 全程锁死，双臂单流
同步下发。

共面定义（用户 12-01 钉死）：共面 = "两个夹爪的末端共面"——两末端在
⊥ 朝向的平面内齐平，判据 (P_R−P_L)·d → 0；转前两爪通常沿朝向错位
（异面），转到位即共面。朝向线平行只是副产品。

用法（PYTHONPATH=/data/galbot/lib flash_pyrt311）：
  python sync_level.py --dry-run   # 打印两爪朝向/末端错位/旋转方案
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
    from align_yaw import norm180, quat_mul, quat_to_R, yaw_elev
    from retract_arms_sync import stream_table
except ImportError as e:
    raise SystemExit(f"依赖缺失（galbot_sdk 或同目录 align_level/align_yaw/retract_arms_sync）：{e}")

HZ = 30.0
POS_TOL = 0.002        # 位置锁死判据 m
JOINT_STEP_CAP = 0.05
EPS_TOL = 0.2          # 仰角（度），小于此视为已水平
OFF_TOL = 0.002        # 末端沿朝向错位判据 m（小于此视为已共面）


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


def plan_arm(ee0, n, yaw_tgt):
    """单臂采样：yaw 线性→yaw_tgt、仰角线性→0 的最小旋转，位置锁死。"""
    P0 = ee0[0:3]
    q0 = ee0[3:7] / np.linalg.norm(ee0[3:7])
    yaw, elev = yaw_elev(q0)
    d_yaw = norm180(yaw_tgt - yaw)
    psi0, eps0 = math.radians(yaw), math.radians(elev)
    d0 = np.array([math.cos(psi0) * math.cos(eps0),
                   math.sin(psi0) * math.cos(eps0),
                   math.sin(eps0)])
    tgts = []
    for i in range(1, n + 1):
        t = i / n
        psi = psi0 + math.radians(d_yaw) * t
        et = eps0 * (1.0 - t)
        d1 = np.array([math.cos(psi) * math.cos(et),
                       math.sin(psi) * math.cos(et),
                       math.sin(et)])
        q1 = quat_mul(min_rot_quat(d0, d1), q0)
        q1 = q1 / np.linalg.norm(q1)
        tgts.append(np.concatenate([P0, q1]))
    return tgts, yaw, elev


def main():
    ap = argparse.ArgumentParser(description="双爪同步摆平（朝向⊥末端连线+仰角归零=末端共面）")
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
        dxy = ee["left_arm"][0:2] - ee["right_arm"][0:2]
        if float(np.linalg.norm(dxy)) < 0.10:
            print("✗ 两末端距离过近，连线轴无法定义", file=sys.stderr)
            return 3
        theta = math.degrees(math.atan2(float(dxy[1]), float(dxy[0])))
        perp = norm180(theta - 90.0)           # ⊥ 末端连线方向（目标 yaw）

        d0L, d0R = heading_of(ee["left_arm"][3:7]), heading_of(ee["right_arm"][3:7])
        off0 = float(np.dot(ee["right_arm"][0:3] - ee["left_arm"][0:3], d0R))
        ang0 = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(d0L, d0R))))))

        yaws, elevs = {}, {}
        for c in ("right_arm", "left_arm"):
            qn = ee[c][3:7] / np.linalg.norm(ee[c][3:7])
            yaws[c], elevs[c] = yaw_elev(qn)
        # ⊥ 方向取与各爪当前 yaw 最近的代表（避免 180° 翻转）
        alt = norm180(perp + 180.0)
        tgts = {c: min((perp, alt), key=lambda t: abs(norm180(t - yaws[c])))
                for c in ("right_arm", "left_arm")}
        plans = {c: plan_arm(ee[c], n, tgts[c])[0] for c in ("right_arm", "left_arm")}
        d_yaws = {c: norm180(tgts[c] - yaws[c]) for c in ("right_arm", "left_arm")}
        print(f"末端连线 θ={theta:+.1f}°，⊥目标 yaw={perp:+.2f}°")
        for c in ("right_arm", "left_arm"):
            print(f"{c:9s} yaw={yaws[c]:+.2f}° → {tgts[c]:+.2f}°（原地转 {d_yaws[c]:+.2f}°）  "
                  f"仰角={elevs[c]:+.2f}° → 0.00°  "
                  f"pos [{', '.join(f'{v:+.4f}' for v in ee[c][0:3])}]")
        print(f"\n现状：末端沿朝向错位 {off0*1000:+.1f} mm（≠0 = 末端异面）  "
              f"两朝向夹角 {ang0:.2f}°")

        if abs(off0) < OFF_TOL and max(abs(elevs["right_arm"]),
                                       abs(elevs["left_arm"])) < EPS_TOL:
            print("已共面且水平（末端错位 <2mm，仰角 <0.2°），无需动作。")
            return 0

        if args.dry_run:
            print(f"dry-run：不运动。方案={n} 点 @30Hz（{n/30:.1f}s），"
                  "双臂同步各转到位、位置与 z 全程锁死。")
            return 0
        if not args.yes:
            input(f"\n⚠ 双腕将同步自转（右 {d_yaws['right_arm']:+.1f}° / "
                  f"左 {d_yaws['left_arm']:+.1f}°，位置不动）。确认后回车…")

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
        off1 = float(np.dot(fin["right_arm"][0:3] - fin["left_arm"][0:3], fR))
        ang1 = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(fL, fR))))))
        print("\n完成：")
        for c in ("right_arm", "left_arm"):
            fyaw, felev = yaw_elev(fin[c][3:7])
            drift = float(np.linalg.norm(fin[c][0:3] - ee[c][0:3])) * 1000
            print(f"  {c:9s} yaw {yaws[c]:+.2f}° → {fyaw:+.2f}°（目标 {tgts[c]:+.2f}°）  "
                  f"仰角 {felev:+.2f}°  位置漂移 {drift:.2f}mm")
        print(f"  末端沿朝向错位 {off0*1000:+.1f} → {off1*1000:+.1f} mm"
              f"（|错位|<2mm = 末端共面）  两朝向夹角 {ang0:.2f}° → {ang1:.2f}°")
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
