"""第6步·定角刚体转身（2026-12-02）：双臂连同件整体旋转指定角度。全刚体
=位置与姿态一起转，两末端相对位姿严格不变（件在手安全）；与 sync_rotate
不同：不修开口轴/仰角，只转角度。

旋转轴（--pivot，默认 left=用户定案 12-02）：
  left   = 左臂夹持点（门轴：左端件位钉死，左爪姿态随件微转、EE 走
           补偿弧，右端绕轴扫大弧）
  center = 两夹持点中点（两端各摆半弧）

角度约定（俯视 xoy 平面，+x 前 / +y 左）：
  正 = 逆时针（右手 +z）；负 = 顺时针。例：--angle -4 = 俯视顺时针 4°。
poses.yaml `tcp_offset:` 非零时旋转基准=真实夹持点（与 sync_rotate 同款），
夹持点间距/每爪 z 全程守卫。

用法（flash_pyrt311 环境）：
  python sync_turn.py --angle -4 --dry-run     # 俯视顺时针 4°（零运动看方案）
  python sync_turn.py --angle -4               # 执行（回车确认）
  python sync_turn.py --angle -4 --grip-pct 1 --grip-effort 60   # 带挤压
  python sync_turn.py --angle 4                # 恢复（逆时针 4°）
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
    from align_level import ik_with_retry, read_ee
    from align_yaw import quat_mul, quat_to_R
    from sync_rotate import rot_z_xy
    from retract_arms_sync import stream_table
except ImportError as e:
    raise SystemExit(f"依赖缺失（galbot_sdk 或同目录工具）：{e}")

HZ = 30.0
POS_TOL = 0.002        # 位置误差判据 m
Z_TOL = 0.0015         # z 锁死判据 m
SPAN_TOL = 0.002       # 夹持点距形变守卫 m
JOINT_STEP_CAP = 0.05
ANG_TOL = 0.2          # 度，已到位判据
CHAINS = ("right_arm", "left_arm")
BISECT_DEPTH = 3                      # 解跳变二分层数（3 层=局部加密至 ~8×）


def nlerp_quat(qa, qb, t):
    """四元数归一化线性插值（相邻网格点角差 <1°，nlerp 误差可忽略）。"""
    qa = qa / np.linalg.norm(qa)
    qb = qb / np.linalg.norm(qb)
    if float(np.dot(qa, qb)) < 0.0:
        qb = -qb
    qm = qa + (qb - qa) * t
    return qm / np.linalg.norm(qm)


def ik_chain(motion, c, t_a, q_a, t_b, depth):
    """从解 q_a（对应 EE 目标 t_a）出发连续解到目标 t_b（7 维 [pos,quat]）。
    相邻解跳变 >JOINT_STEP_CAP 时在目标空间二分插中间点递归——数值性翻支
    在细分辨率下消失；depth 用尽仍跳变=真解分支不连通，返回 None。"""
    q, errm = ik_with_retry(motion, c, t_b, q_a, check_step=False)
    if q is None:
        return None, errm
    if float(np.abs(q - q_a).max()) <= JOINT_STEP_CAP:
        return [q], None
    if depth <= 0:
        return None, (f"二分 {BISECT_DEPTH} 层后仍跳变 "
                      f"{float(np.abs(q - q_a).max()):.3f}rad（真翻支）"
                      f"  上一点={['%+.3f' % v for v in q_a]}"
                      f"  跳变解={['%+.3f' % v for v in q]}")
    t_m = np.concatenate([(t_a[:3] + t_b[:3]) / 2.0,
                          nlerp_quat(t_a[3:7], t_b[3:7], 0.5)])
    left, err = ik_chain(motion, c, t_a, q_a, t_m, depth - 1)
    if left is None:
        return None, err
    right, err = ik_chain(motion, c, t_m, left[-1], t_b, depth - 1)
    if right is None:
        return None, err
    return left + right, None


def run(robot, motion, *, angle=-4.0, samples=45, grip=None, pivot="left",
        yes=False, dry_run=False, settle=True):
    """单阶段执行（pose_prep 链式调用入口）：不 init/shutdown，调用方管理生命周期。
    angle 单位度，正=俯视逆时针/负=俯视顺时针；pivot="left"=绕左臂夹持点
    （门轴）/"center"=绕两夹持点中点；grip=(width, speed, effort) 时
    运动全程双爪按该宽度挤压（保持夹紧防滑）。"""
    n = max(2, samples)
    try:
        time.sleep(1.0 if settle else 0.2)

        ee = {c: read_ee(motion, c) for c in CHAINS}
        # TCP 偏移（与 sync_rotate 同源）：基准=真实夹持点 EE+R·tcp
        tcp = {"right_arm": [0.0, 0.0, 0.0], "left_arm": [0.0, 0.0, 0.0]}
        try:
            t = yaml.safe_load((Path(__file__).resolve().parent / "poses.yaml")
                               .read_text(encoding="utf-8")).get("tcp_offset") or {}
            for c in CHAINS:
                if c in t:
                    tcp[c] = [float(v) for v in list(t[c])[:3]]
        except Exception:
            pass
        R0 = {c: quat_to_R(ee[c][3:7] / np.linalg.norm(ee[c][3:7])) for c in CHAINS}
        base = {c: ee[c][0:3] + R0[c] @ np.array(tcp[c], dtype=float) for c in CHAINS}
        tcp_on = max(float(np.linalg.norm(tcp[c])) for c in CHAINS) > 1e-6
        bp = "夹持点" if tcp_on else "末端"

        P_R, P_L = base["right_arm"], base["left_arm"]
        dxy = P_L[0:2] - P_R[0:2]
        if float(np.linalg.norm(dxy)) < 0.10:
            print("✗ 两基准点距离过近，无法定义转身", file=sys.stderr)
            return 3
        theta0 = math.degrees(math.atan2(float(dxy[1]), float(dxy[0])))
        span0 = float(np.linalg.norm(P_L - P_R))
        if pivot == "left":
            center = np.array(P_L)             # 旋转轴 = 左臂夹持点（门轴，保持原位）
        else:
            center = (P_R + P_L) / 2.0         # 旋转中心 = 中点（保持原位）

        d = float(angle)
        sense = "俯视顺时针" if d < 0 else "俯视逆时针"
        axis_txt = (f"轴过左臂夹持点 [{center[0]:+.4f}, {center[1]:+.4f}]（左端钉死）"
                    if pivot == "left" else
                    f"中点保持 [{center[0]:+.4f}, {center[1]:+.4f}]")
        print(f"{bp}连线 θ={theta0:+.2f}° → {norm180p(theta0 + d):+.2f}°"
              f"（转身 {d:+.1f}°={sense} {abs(d):.1f}°，{axis_txt}）")
        for c in CHAINS:
            fin_xy = rot_z_xy(base[c][0:2], center[0:2], math.radians(d))
            dx = (fin_xy[0] - base[c][0]) * 1000
            dy = (fin_xy[1] - base[c][1]) * 1000
            print(f"  {c:9s} {bp}弧线位移 [{dx:+.1f}, {dy:+.1f}] mm → "
                  f"终位 [{fin_xy[0]:+.4f}, {fin_xy[1]:+.4f}]  "
                  f"z={base[c][2]:+.4f}（不变）  姿态随件刚体旋转 {d:+.1f}°")
        print(f"约束：{bp}间距刚体不变（{'爪' if not tcp_on else '夹持点'}距 "
              f"{span0*1000:.1f}mm）、z 每爪不变、姿态随件整体旋转、"
              f"转轴={'左臂夹持点' if pivot == 'left' else '中点'}")

        if abs(d) < ANG_TOL:
            print("已到位（|角度|<0.2°），无需动作。")
            return 0

        # 同步插值（零运动规划）：全刚体——位置绕中点竖轴旋转 + 姿态随件转；
        # 解跳变自动二分细化（ik_chain）：中间解进下发表（流更细不更粗），
        # 网格点保留全套 FK 守卫，二分中间点走同一路径由 z/间距守卫覆盖
        q0 = {c: ee[c][3:7] / np.linalg.norm(ee[c][3:7]) for c in CHAINS}
        n = max(n, int(abs(d) * 4) + 1)        # 大转角加密 ~0.25°/点
        q_prev, tgt_prev = {}, {}
        samples_tab = []
        pos_err_max = z_err_max = span_err_max = j_step_max = 0.0
        PLAN_TRIES = 3                       # 求解器近极限区随机翻支，重掷整段
        i, plan_attempt = 0, 1
        while i < n:
            try:
                i += 1
                t = i / n
                ang = math.radians(d) * t
                row, row_G = {}, {}
                for c in CHAINS:
                    xy = rot_z_xy(base[c][0:2], center[0:2], ang)
                    G_t = np.array([xy[0], xy[1], base[c][2]])
                    qz = np.array([0.0, 0.0, math.sin(ang / 2), math.cos(ang / 2)])
                    qt = quat_mul(qz, q0[c])
                    qt = qt / np.linalg.norm(qt)
                    r_loc = np.array(tcp[c], dtype=float)
                    ee_t = G_t - quat_to_R(qt) @ r_loc  # EE 反向补偿：夹持点走刚体弧
                    tgt = np.concatenate([ee_t, qt])
                    if c not in q_prev:
                        q, errm = ik_with_retry(motion, c, tgt, None)
                        if q is None:
                            raise RuntimeError(f"{c}@{i}/{n} {errm}")
                        sols = [q]
                    else:
                        sols, errm = ik_chain(motion, c, tgt_prev[c], q_prev[c],
                                              tgt, BISECT_DEPTH)
                        if sols is None:
                            raise RuntimeError(f"{c}@{i}/{n} {errm}")
                    G_end = None
                    for q in sols:
                        if c in q_prev:
                            j_step_max = max(j_step_max,
                                             float(np.abs(q - q_prev[c]).max()))
                        st2, fk = motion.forward_kinematics(
                            f"{c}_end_effector_mount_link", "base_link",
                            {c: q.tolist()})
                        if st2 != gm.MotionStatus.SUCCESS:
                            raise RuntimeError(f"FK 失败 {c}@{i}/{n}")
                        fkv = np.array(fk, dtype=float)
                        G_end = fkv[0:3] + quat_to_R(
                            fkv[3:7] / np.linalg.norm(fkv[3:7])) @ r_loc
                        ze = abs(G_end[2] - base[c][2])
                        z_err_max = max(z_err_max, ze)
                        if ze > Z_TOL:
                            raise RuntimeError(f"z 位移超差 {c}@{i}/{n}: "
                                               f"{ze*1000:.1f}mm")
                        spane = abs(float(np.linalg.norm(
                            G_end - base[("left_arm" if c == "right_arm"
                                          else "right_arm")])) - span0)
                        span_err_max = max(span_err_max, spane)
                        if spane > SPAN_TOL:
                            raise RuntimeError(f"{bp}距形变 {c}@{i}/{n}: "
                                               f"{spane*1000:.1f}mm")
                        q_prev[c] = q
                    row[c], row_G[c] = sols, G_end
                    tgt_prev[c] = tgt
                    pe = float(np.linalg.norm(G_end - G_t))
                    pos_err_max = max(pos_err_max, pe)
                    if pe > POS_TOL:
                        raise RuntimeError(f"位置误差 {c}@{i}/{n}: {pe*1000:.1f}mm")
                # 双臂本格解数可能不同（二分只在单臂发生）：短侧末解保持逐拍补齐
                k = max(len(row["right_arm"]), len(row["left_arm"]))
                ra = row["right_arm"] + [row["right_arm"][-1]] * (k - len(row["right_arm"]))
                la = row["left_arm"] + [row["left_arm"][-1]] * (k - len(row["left_arm"]))
                for jr, jl in zip(ra, la):
                    samples_tab.append(np.concatenate([jr, jl]))   # 右7 + 左7
            except RuntimeError as exc:
                if plan_attempt < PLAN_TRIES and "真翻支" in str(exc):
                    plan_attempt += 1
                    print(f"⚠ @i={i} 真翻支，重掷整段规划 {plan_attempt}/{PLAN_TRIES}"
                          "（求解器近极限区随机翻支，重掷换分支）", flush=True)
                    q_prev, tgt_prev = {}, {}
                    samples_tab = []
                    pos_err_max = z_err_max = span_err_max = j_step_max = 0.0
                    i = 0
                    continue
                raise

        print(f"规划完成：{n} 点 @30Hz（{n/30:.1f}s）  z 误差峰值 {z_err_max*1000:.2f}mm  "
              f"{bp}距形变峰值 {span_err_max*1000:.2f}mm  位置误差峰值 {pos_err_max*1000:.2f}mm  "
              f"关节步峰值 {j_step_max*1000:.1f}mrad"
              + (f"  爪挤压 width={grip[0]*1000:.1f}mm effort={grip[2]:.0f}" if grip else ""))

        if dry_run:
            print("dry-run：不运动。")
            return 0
        if not yes:
            input(f"\n⚠ 双臂将随件整体转身 {d:+.1f}°（{sense} {abs(d):.1f}°），"
                  "间距/z 刚体不变。确认无遮挡、急停可及后回车…")

        for c in CHAINS:
            st_a = robot.acquire_controller(f"{c}_pvt_ctrl")
            st_s = robot.start_controller(c)
            print(f"[ctrl] {c}: acquire={st_a} start={st_s}")
            if st_s != gm.ControlStatus.SUCCESS:
                print(f"✗ {c} start 失败，中止", file=sys.stderr)
                return 6

        print("下发中…")
        rc = stream_table(robot, samples_tab, 1.0 / HZ, grip=grip)
        if rc:
            return rc
        time.sleep(0.5 if settle else 0.25)

        fin = {c: read_ee(motion, c) for c in CHAINS}
        finq = {c: fin[c][3:7] / np.linalg.norm(fin[c][3:7]) for c in CHAINS}
        finB = {c: fin[c][0:3] + quat_to_R(finq[c]) @ np.array(tcp[c], dtype=float)
                for c in CHAINS}
        span1 = float(np.linalg.norm(finB["left_arm"] - finB["right_arm"]))
        dxy1 = finB["left_arm"][0:2] - finB["right_arm"][0:2]
        theta1 = math.degrees(math.atan2(float(dxy1[1]), float(dxy1[0])))
        print("\n完成：")
        ok = True
        for c in CHAINS:
            dz = (finB[c][2] - base[c][2]) * 1000
            print(f"  {c:9s} {bp}pos [{', '.join(f'{v:+.4f}' for v in finB[c][0:3])}]  "
                  f"z 漂移 {dz:+.2f}mm")
            if abs(dz) > 2.0:
                ok = False
        res = abs(norm180p(theta1 - (theta0 + d)))
        print(f"  {bp}连线 θ {theta0:+.2f}° → {theta1:+.2f}°（目标 {norm180p(theta0 + d):+.2f}°，"
              f"残差 {res:.2f}°）  {bp}距 {span0*1000:.1f} → {span1*1000:.1f} mm"
              f"（形变 {(span1-span0)*1000:+.2f}）")
        if res > 0.5 or abs(span1 - span0) > SPAN_TOL:
            ok = False
        return 0 if ok else 5
    except KeyboardInterrupt:
        print("\n已中断", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"定角转身失败：{exc}", file=sys.stderr)
        return 1


def norm180p(a):
    """归一化到 (-180, 180]。"""
    return ((a + 180.0) % 360.0) - 180.0


def main():
    ap = argparse.ArgumentParser(description="第6步·双臂随件定角刚体转身（--pivot 选转轴）")
    ap.add_argument("--angle", type=float, default=-4.0,
                    help="转身角度 deg：正=俯视逆时针、负=俯视顺时针（默认 -4=顺时针 4°）")
    ap.add_argument("--pivot", choices=["left", "center"], default="left",
                    help="转轴：left=左臂夹持点（门轴，左端钉死；默认）/"
                         "center=两夹持点中点")
    ap.add_argument("--samples", type=int, default=45,
                    help="插值点数下限（按转角自动加密 ~1°/点）")
    ap.add_argument("--grip-pct", type=float, default=None,
                    help="带件转身：全程双爪挤压行程百分比 0-100（优先于 --grip-width）")
    ap.add_argument("--grip-width", type=float, default=None, help="同 --grip-pct 但绝对宽度 m")
    ap.add_argument("--grip-speed", type=float, default=0.15, help="爪速度帽 m/s")
    ap.add_argument("--grip-effort", type=float, default=60.0, help="爪夹持力上限 N·m（上限 100）")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--yes", action="store_true")
    args = ap.parse_args()

    grip = None
    if args.grip_pct is not None:
        pct = max(0.0, min(100.0, args.grip_pct))
        args.grip_width = 0.007 + pct / 100.0 * (0.11 - 0.007)
    if args.grip_width is not None:
        if not (0.007 <= args.grip_width <= 0.11):
            print("✗ --grip-width 超出爪行程 0.007–0.11 m", file=sys.stderr)
            return 3
        grip = (args.grip_width, args.grip_speed, args.grip_effort)

    robot, motion = GalbotRobot(), GalbotMotion()
    try:
        if not robot.init(set()) or not motion.init():
            print("✗ init 失败"); return 2
        return run(robot, motion, angle=args.angle, samples=args.samples,
                   grip=grip, pivot=args.pivot, yes=args.yes, dry_run=args.dry_run)
    finally:
        robot.request_shutdown()
        robot.wait_for_shutdown()
        robot.destroy()


if __name__ == "__main__":
    raise SystemExit(main())
