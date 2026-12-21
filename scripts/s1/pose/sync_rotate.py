"""第二步·同步转身+朝向靠齐（2026-12-01 定稿）：一个动作同步完成两件事——
①双臂"手持棍"绕竖轴刚体旋转（两末端相对位置不变，左臂向前右臂向后
各沿弧线），把两末端连线转到纯横向（θ→90°，两末端 x 对齐=同一标准 yz
平面）；②同一时间轴上两爪开口轴（夹爪 y 轴=用户视觉朝向，12-01 实测
该轴已在 ±y 附近、x 轴才是前向轴）同步转向 y 方向水平（yaw→±90° 取
较近者，仰角→0），与转身同进度同步到达，不分步，修正均为小角度。

末端间距/方向/每爪 z 全程锁死（位置刚体）；腕部姿态相对棍子会转动
（相对姿态变化）→ 属抓取前空手整形动作，件在手勿用。
旋转中心=两末端中点（保持原位）；对中（中点 y→0）用 center_arms 收尾。
poses.yaml `tcp_offset:` 非零时（12-02）：旋转/平面基准=真实夹持点
（EE+R·tcp）——件轴按夹持点进标准 yoz 平面、腕转绕夹持点（EE 反向
补偿走弧），夹持点间距刚体不变；tcp 全零时行为与旧版逐位一致。

流程：step2_start 复位 → sync_rotate（本工具，转身+靠齐一步到位）→
center_arms（中线对齐）。

用法（flash_pyrt311 环境）：
  python sync_rotate.py --dry-run               # 零运动先验规划（含 IK 可行性）
  python sync_rotate.py                         # 执行（回车确认）
  python sync_rotate.py --yaw-target posy       # 开口轴指定 +y（默认取较近的 ±y）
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
    import yaml
    from align_level import ik_with_retry, read_ee
    from align_yaw import POSES, norm180, quat_mul, quat_to_R
    from sync_level import heading_of, min_rot_quat
    from retract_arms_sync import stream_table
except ImportError as e:
    raise SystemExit(f"依赖缺失（galbot_sdk 或同目录 align_level/align_yaw/sync_level/retract_arms_sync）：{e}")

HZ = 30.0
POS_TOL = 0.002        # 位置误差判据 m
Z_TOL = 0.0015         # z 锁死判据 m
SPAN_TOL = 0.003       # 爪距形变守卫 m（IK 逐点噪声级；12-20 放宽 2→3mm：
                       # ⓪躯干抬升后臂系高位伸展构型（z~1.27/爪距 777mm）逐采样
                       # 噪声实测 2.1mm，与 retract_arms_sync 同族守卫 0.003 对齐）
JOINT_STEP_CAP = 0.05
ANG_TOL = 0.2          # 度，已到位判据


def rot_z_xy(xy, center, ang):
    """水平点绕竖轴（过 center）旋转 ang rad，z 不变。"""
    rel = xy - center
    ca, sa = math.cos(ang), math.sin(ang)
    return np.array([center[0] + rel[0] * ca - rel[1] * sa,
                     center[1] + rel[0] * sa + rel[1] * ca])


def run(robot, motion, *, samples=45, yaw_target="auto", yes=False, dry_run=False, grip=None,
        settle=True):
    """单阶段执行（pose_prep 链式调用入口）：不 init/shutdown，调用方管理生命周期。
    grip=(width, speed, effort) 时运动全程双爪按该宽度同批下发（保持挤压防滑）。"""
    n = max(2, samples)
    try:
        time.sleep(1.0 if settle else 0.2)

        ee = {c: read_ee(motion, c) for c in ("right_arm", "left_arm")}
        # TCP 偏移（12-02，与 align_yaw 同源）：poses.yaml tcp_offset 非零时
        # 旋转基准=真实夹持点 EE+R·tcp。
        tcp = {"right_arm": [0.0, 0.0, 0.0], "left_arm": [0.0, 0.0, 0.0]}
        try:
            t = yaml.safe_load(POSES.read_text(encoding="utf-8")).get("tcp_offset") or {}
            for c in ("right_arm", "left_arm"):
                if c in t:
                    tcp[c] = [float(v) for v in list(t[c])[:3]]
        except Exception:
            pass
        R0 = {c: quat_to_R(ee[c][3:7] / np.linalg.norm(ee[c][3:7]))
              for c in ("right_arm", "left_arm")}
        C_pt = {c: ee[c][0:3] + R0[c] @ np.array(tcp[c], dtype=float)
                for c in ("right_arm", "left_arm")}
        tcp_on = max(float(np.linalg.norm(tcp[c]))
                     for c in ("right_arm", "left_arm")) > 1e-6
        base = C_pt if tcp_on else {c: ee[c][0:3] for c in ("right_arm", "left_arm")}
        bp = "夹持点" if tcp_on else "末端"
        P_R, P_L = base["right_arm"], base["left_arm"]
        dxy = P_L[0:2] - P_R[0:2]
        if float(np.linalg.norm(dxy)) < 0.10:
            print("✗ 两末端距离过近，无法定义旋转", file=sys.stderr)
            return 3
        theta = math.degrees(math.atan2(float(dxy[1]), float(dxy[0])))
        delta = norm180(90.0 - theta)          # 装配体需绕竖轴旋转的角度
        span0 = float(np.linalg.norm(P_L - P_R))
        center = (P_R + P_L) / 2.0             # 旋转中心 = 两末端中点（保持原位）

        yaws, elevs = {}, {}   # 开口轴（夹爪 y 轴=用户视觉朝向）的方位/仰角
        for c in ("right_arm", "left_arm"):
            qn = ee[c][3:7] / np.linalg.norm(ee[c][3:7])
            ay = quat_to_R(qn)[:, 1]
            yaws[c] = math.degrees(math.atan2(ay[1], ay[0]))
            elevs[c] = math.degrees(math.asin(max(-1.0, min(1.0, ay[2]))))
        cands = {"posy": 90.0, "negy": -90.0}
        psi_t = {c: (min(cands.values(), key=lambda t: abs(norm180(t - yaws[c])))
                     if yaw_target == "auto" else cands[yaw_target])
                 for c in ("right_arm", "left_arm")}
        d_yaw = {c: norm180(psi_t[c] - yaws[c]) for c in ("right_arm", "left_arm")}

        print(f"{bp}连线 θ={theta:+.2f}° → 90.00°（装配体绕竖轴旋转 {delta:+.2f}°，"
              f"中点保持 [{center[0]:+.4f}, {center[1]:+.4f}]）")
        for c in ("right_arm", "left_arm"):
            fin_xy = rot_z_xy(base[c][0:2], center[0:2], math.radians(delta))
            dx = (fin_xy[0] - base[c][0]) * 1000
            dy = (fin_xy[1] - base[c][1]) * 1000
            print(f"{c:9s} 开口轴(y) yaw={yaws[c]:+.2f}° → {psi_t[c]:+.2f}°"
                  f"（腕转 {d_yaw[c]:+.2f}°，同步靠齐 y 向水平）  "
                  f"开口仰角={elevs[c]:+.2f}° → 0.00°  "
                  f"{bp} z={base[c][2]:+.4f}（不变）  弧线位移 [{dx:+.1f}, {dy:+.1f}] mm → "
                  f"终位 [{fin_xy[0]:+.4f}, {fin_xy[1]:+.4f}]")
        print(f"约束：{bp}间距/方向刚体不变（{'爪' if not tcp_on else '夹持点'}距 "
              f"{span0*1000:.1f}mm）、z 每爪不变、两爪开口轴与转身同进度同步转向 y 水平")

        n = max(n, int(max(abs(delta), max(abs(v) for v in d_yaw.values()))) + 1)
        if abs(delta) < ANG_TOL and max(abs(v) for v in d_yaw.values()) < ANG_TOL and \
                max(abs(v) for v in elevs.values()) < ANG_TOL:
            print("已到位（转角/朝向/仰角均 <0.2°），无需动作。")
            return 0

        # 同步插值（零运动规划）：位置=基准点（夹持点）持棍绕中点竖轴旋转；
        # 开口轴=yaw→±y、仰角→0；EE 反向绕夹持点补偿（tcp 全零=原样）
        q0 = {c: ee[c][3:7] / np.linalg.norm(ee[c][3:7]) for c in ("right_arm", "left_arm")}
        d0h = {c: quat_to_R(q0[c])[:, 1] for c in ("right_arm", "left_arm")}
        q_prev, samples = {}, []
        pos_err_max = z_err_max = span_err_max = j_step_max = 0.0
        for i in range(1, n + 1):
            t = i / n
            ang = math.radians(delta) * t
            row = []
            for c in ("right_arm", "left_arm"):
                xy = rot_z_xy(base[c][0:2], center[0:2], ang)
                G_t = np.array([xy[0], xy[1], base[c][2]])
                psi = math.radians(yaws[c] + d_yaw[c] * t)
                et = math.radians(elevs[c]) * (1.0 - t)
                d1 = np.array([math.cos(psi) * math.cos(et),
                               math.sin(psi) * math.cos(et),
                               math.sin(et)])
                qt = quat_mul(min_rot_quat(d0h[c], d1), q0[c])
                r_loc = np.array(tcp[c], dtype=float)
                ee_t = G_t - quat_to_R(qt) @ r_loc          # EE 反向补偿：夹持点走刚体弧
                tgt = np.array([ee_t[0], ee_t[1], ee_t[2], 0.0, 0.0, 0.0, 1.0])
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
                G = fkv[0:3] + quat_to_R(fkv[3:7] / np.linalg.norm(fkv[3:7])) @ r_loc
                ze = abs(G[2] - base[c][2])
                z_err_max = max(z_err_max, ze)
                if ze > Z_TOL:
                    raise RuntimeError(f"z 位移超差 {c}@{i}/{n}: {ze*1000:.1f}mm")
                spane = abs(float(np.linalg.norm(G - base[("left_arm" if c == "right_arm"
                                                           else "right_arm")])) - span0)
                span_err_max = max(span_err_max, spane)
                if spane > SPAN_TOL:
                    raise RuntimeError(f"{bp}距形变 {c}@{i}/{n}: {spane*1000:.1f}mm")
                pe = float(np.linalg.norm(G - G_t))
                pos_err_max = max(pos_err_max, pe)
                if pe > POS_TOL:
                    raise RuntimeError(f"位置误差 {c}@{i}/{n}: {pe*1000:.1f}mm")
                q_prev[c] = q
                row.append(q)
            samples.append(np.concatenate([row[0], row[1]]))   # 右7 + 左7

        print(f"规划完成：{n} 点 @30Hz（{n/30:.1f}s）  z 误差峰值 {z_err_max*1000:.2f}mm  "
              f"爪距形变峰值 {span_err_max*1000:.2f}mm  位置误差峰值 {pos_err_max*1000:.2f}mm  "
              f"关节步峰值 {j_step_max*1000:.1f}mrad")

        if dry_run:
            print("dry-run：不运动。")
            return 0
        if not yes:
            input(f"\n⚠ 双臂将同步完成：持棍转身 {delta:+.1f}° + 两爪开口轴转向 y 水平"
                  f"（右 {d_yaw['right_arm']:+.1f}° / 左 {d_yaw['left_arm']:+.1f}°），"
                  f"{bp}间距刚体不变。确认无遮挡、急停可及后回车…")

        for c in ("right_arm", "left_arm"):
            st_a = robot.acquire_controller(f"{c}_pvt_ctrl")
            st_s = robot.start_controller(c)
            print(f"[ctrl] {c}: acquire={st_a} start={st_s}")
            if st_s != gm.ControlStatus.SUCCESS:
                print(f"✗ {c} start 失败，中止（可跑 mission/probe_ctrl_state.py 诊断）",
                      file=sys.stderr)
                return 6

        print("下发中…")
        rc = stream_table(robot, samples, 1.0 / HZ, grip=grip)
        if rc:
            return rc
        time.sleep(0.5 if settle else 0.25)

        fin = {c: read_ee(motion, c) for c in ("right_arm", "left_arm")}
        finC = {c: fin[c][0:3] + quat_to_R(fin[c][3:7] / np.linalg.norm(fin[c][3:7]))
                @ np.array(tcp[c], dtype=float) for c in ("right_arm", "left_arm")}
        fR, fL = finC["right_arm"], finC["left_arm"]
        span1 = float(np.linalg.norm(fL - fR))
        print("\n完成：")
        res = 0.0
        for c in ("right_arm", "left_arm"):
            qn = fin[c][3:7] / np.linalg.norm(fin[c][3:7])
            ay = quat_to_R(qn)[:, 1]
            fyaw = math.degrees(math.atan2(ay[1], ay[0]))
            felev = math.degrees(math.asin(max(-1.0, min(1.0, ay[2]))))
            r = norm180(fyaw - psi_t[c])
            res = max(res, abs(r))
            dz = (finC[c][2] - base[c][2]) * 1000
            print(f"  {c:9s} 开口轴(y) yaw→{fyaw:+.2f}°（目标 {psi_t[c]:+.2f}°，"
                  f"残差 {r:+.2f}°）  开口仰角 {felev:+.2f}°  "
                  f"{bp}pos [{', '.join(f'{v:+.4f}' for v in finC[c][0:3])}]  z 漂移 {dz:+.2f}mm")
        dx_fin = (fR[0] - fL[0]) * 1000
        print(f"  两{bp} x 差 → {dx_fin:+.2f} mm（|x差|<3mm ⇒ 同一标准 yz 平面）  "
              f"{'爪' if not tcp_on else '夹持点'}距 {span0*1000:.1f} → {span1*1000:.1f} mm（形变 "
              f"{(span1-span0)*1000:+.2f}）")
        ok = abs(dx_fin) <= 3 and abs(span1 - span0) <= 0.002 and res <= 1.0
        return 0 if ok else 5
    except KeyboardInterrupt:
        print("\n已中断", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"同步转身失败：{exc}", file=sys.stderr)
        return 1


def main():
    ap = argparse.ArgumentParser(description="双臂持棍式转身 + 两爪开口轴同步靠齐 y 向水平（一步到位）")
    ap.add_argument("--samples", type=int, default=45, help="插值点数下限（按最大转角自动加密 ~1°/点）")
    ap.add_argument("--yaw-target", choices=["auto", "posy", "negy"], default="auto",
                    help="朝向靠齐目标：auto=±y 中较近者（默认），posy=+90°，negy=−90°")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--yes", action="store_true")
    args = ap.parse_args()

    robot, motion = GalbotRobot(), GalbotMotion()
    try:
        if not robot.init(set()) or not motion.init():
            print("✗ init 失败"); return 2
        return run(robot, motion, samples=args.samples, yaw_target=args.yaw_target,
                   yes=args.yes, dry_run=args.dry_run)
    finally:
        robot.request_shutdown()
        robot.wait_for_shutdown()
        robot.destroy()


if __name__ == "__main__":
    raise SystemExit(main())
