"""sync_stand.py — 同步立件：绕双爪连线轴（span 轴）定角刚体旋转（2026-12-07）。

场景（斜面钣金工作流）：件已沿法线拔出料架销轴、悬空。本工具把件平面
从当前倾角（≈平行料架斜面）刚体转到竖直：
  旋转轴 = 两 EE 连线（轴穿过双爪 → 爪位置全程锁定，零平移）
  双爪姿态绕该轴同步转 φ（刚体，相对位姿不变=件在手合法动作）
  φ 默认自动 = 现场算「平面法线转到水平」所需角；--angle 手动指定。
侧视图前提（件平面成一条线）不依赖夹取历史：两抓取点恒在件平面上，
连线即旋转轴；夹紧起相对位姿冻结，直不直由 --inspect 现状体检说话。

红线合规：件在手只做刚体同步家族——本工具=纯刚体旋转，span 数学恒定，
守卫只做执行层校验（位置锁定/限位/步进）。

模式：
  --inspect   只读体检：span/轴/平面法线/倾角/自动 φ/双爪轴偏差/关节余量
  --probe     φ 扫描（10° 分段干跑+二分）：报每档限位余量，墙在哪一度
  默认        真转（--dry-run 只规划）
  --pivot-offset D  转轴沿 +n̂ 抬高 D 米（悬空偏轴）——铰链模式（默认，
              轴过双爪）在本姿态家族 ~47° 有解支墙；抬 10-15cm 全程 65.6°
              通（12-07 实测），代价=爪沿弧线位移（立件+朝墙运输合成）
用法（flash_pyrt311 环境）：
  python sync_stand.py --inspect
  python sync_stand.py --probe --pivot-offset 0.15
  python sync_stand.py --dry-run --pivot-offset 0.15   # 自动 φ（零运动）
  python sync_stand.py --pivot-offset 0.15 --grip-pct 1 --grip-effort 100
⚠ 会真实运动双臂。偏轴模式下爪扫掠半径=--pivot-offset，确认弧线包络
  无遮挡、急停可及。
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

try:
    import galbot_sdk.s1 as gm
    from galbot_sdk.s1 import GalbotMotion, GalbotRobot
except ImportError:
    raise SystemExit("缺 galbot_sdk：PYTHONPATH=/data/galbot/lib 再跑")

try:
    sys.path.insert(0, __file__.rsplit("/", 1)[0])
    from align_level import BISECT_DEPTH, ik_chain, ik_with_retry, quat_to_R, read_ee
    from retract_arms_sync import (ARM_NAMES, JOINT_STEP_CAP, LIM_MARGIN,
                                   POS_TOL, SPAN_TOL, load_limits, stream_table)
except ImportError as e:
    raise SystemExit(f"缺同目录工具链：{e}")

CHAINS = ("right_arm", "left_arm")
DT = 1.0 / 30.0
ORI_TOL = 0.02          # FK 姿态 vs 目标角偏差容限 rad（IK 精度兜底）


def quat_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw,
                     aw * bw - ax * bx - ay * by - az * bz])


def axis_quat(u, theta):
    """绕单位轴 u 转 theta 的四元数（world 系前乘用）。"""
    s = math.sin(theta / 2.0)
    return np.array([u[0] * s, u[1] * s, u[2] * s, math.cos(theta / 2.0)])


def _is_exact(motion, chain, tgt, q, pos_tol=5e-4, ori_tol=3e-3):
    st, fk = motion.forward_kinematics(
        f"{chain}_end_effector_mount_link", "base_link", {chain: q.tolist()})
    if st != gm.MotionStatus.SUCCESS:
        return False
    f = np.asarray(fk, dtype=float)
    if float(np.linalg.norm(f[0:3] - tgt[0:3])) > pos_tol:
        return False
    return quat_angle(f[3:7], tgt[3:7]) <= ori_tol


def gn_refine(motion, chain, tgt, q_seed, iters=30):
    """6D GN 精化（全 7 关节自由）：SDK IK 偶发松收敛（返回成功但姿态差
    数度，12-07 立件旋转实测 3.75°）时的确定性兜底——数值雅可比+LM，
    残差磨到 pos<0.3mm/rot<0.5mrad。失败返回 None。"""
    R_t, p_t = quat_to_R(tgt[3:7]), tgt[0:3]
    q = np.array(q_seed, dtype=float)
    lims = load_limits().get(chain)

    def resid(qv):
        st, fk = motion.forward_kinematics(
            f"{chain}_end_effector_mount_link", "base_link",
            {chain: qv.tolist()})
        if st != gm.MotionStatus.SUCCESS:
            raise RuntimeError("FK 失败")
        f = np.asarray(fk, dtype=float)
        e_p = f[0:3] - p_t
        Re = R_t @ quat_to_R(f[3:7]).T
        tr = min(1.0, max(-1.0, (float(np.trace(Re)) - 1.0) / 2.0))
        ang = math.acos(tr)
        if ang < 1e-8:
            e_r = np.zeros(3)
        else:
            e_r = ang / (2.0 * math.sin(ang)) * np.array(
                [Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0],
                 Re[1, 0] - Re[0, 1]])
        return np.concatenate([e_p, e_r])

    e = resid(q)
    lam = 1e-3
    for _ in range(iters):
        if (float(np.linalg.norm(e[0:3])) < 3e-4
                and float(np.linalg.norm(e[3:6])) < 5e-4):
            return q
        J = np.zeros((6, 7))
        for k in range(7):
            dq = np.zeros(7)
            dq[k] = 1e-5
            J[:, k] = (resid(q + dq) - e) / 1e-5
        ok = False
        for _try in range(6):
            dq_f = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(6), e)
            nn = float(np.linalg.norm(dq_f))
            if nn > 0.05:
                dq_f *= 0.05 / nn
            qt = q - dq_f
            if lims:
                for k in range(7):
                    plb, pub = lims[k]
                    qt[k] = min(max(qt[k], plb + 0.01), pub - 0.01)
            et = resid(qt)
            if float(np.linalg.norm(et)) < float(np.linalg.norm(e)):
                q, e = qt, et
                lam = max(lam * 0.3, 1e-6)
                ok = True
                break
            lam *= 10
        if not ok:
            return None
    return None


def ik_exact(motion, chain, tgt, seed, tries=3):
    """SDK IK + 验收 + GN 兜底：保证返回解位姿精确（非仅服务层成功）。"""
    last = None
    for _ in range(tries):
        q, err = ik_with_retry(motion, chain, tgt, seed)
        if q is None:
            last = err
            continue
        if _is_exact(motion, chain, tgt, q):
            return q, None
        r = gn_refine(motion, chain, tgt, q)
        if r is not None:
            return r, None
        last = "SDK 解不精确且 GN 不收敛"
    return None, last


def polish_sols(motion, chain, tgt, sols):
    """ik_chain 中间解逐个验收+精化（全部会进下发表，必须个个精确）。"""
    out = []
    for q in sols:
        if _is_exact(motion, chain, tgt, q):
            out.append(q)
            continue
        r = gn_refine(motion, chain, tgt, q)
        if r is None:
            return None
        out.append(r)
    return out


def quat_angle(qa, qb):
    d = abs(float(np.dot(qa / np.linalg.norm(qa), qb / np.linalg.norm(qb))))
    return 2.0 * math.acos(min(1.0, d))


def analyze(motion, grip_mount_deg=0.0):
    """读双爪 → span 轴/平面法线/倾角/到竖直的候选角。返回 dict。
    grip_mount_deg：新爪安装角（绕法兰 y，12-10 实测 20.5）——件面法线
    用物理前向（法兰x·cosδ − 法兰z·sinδ）代替裸法兰 x；0=旧爪行为。"""
    cur = {c: read_ee(motion, c) for c in CHAINS}
    for c in CHAINS:
        cur[c][3:7] /= np.linalg.norm(cur[c][3:7])
    span_v = cur["right_arm"][0:3] - cur["left_arm"][0:3]
    span0 = float(np.linalg.norm(span_v))
    u = span_v / span0
    axes = {c: quat_to_R(cur[c][3:7])[:, 0] for c in CHAINS}
    if grip_mount_deg:
        cd = math.cos(math.radians(grip_mount_deg))
        sd = math.sin(math.radians(grip_mount_deg))
        for c in CHAINS:
            zc = quat_to_R(cur[c][3:7])[:, 2]
            axes[c] = axes[c] * cd - zc * sd
            axes[c] /= np.linalg.norm(axes[c])
    dev = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(
        axes["right_arm"] / np.linalg.norm(axes["right_arm"]),
        axes["left_arm"] / np.linalg.norm(axes["left_arm"])))))))
    v = axes["right_arm"] + axes["left_arm"]
    n = v / np.linalg.norm(v)
    if n[2] < 0:
        n = -n                                # 法线取朝上侧
    tilt = math.degrees(math.asin(min(1.0, max(-1.0, float(n[2])))))
    out = {"cur": cur, "u": u, "span0": span0, "n": n, "tilt": tilt,
           "dev": dev, "axes": axes}
    a = n - float(np.dot(n, u)) * u           # 法线的 ⊥u 分量
    if float(np.linalg.norm(a)) < 1e-6:
        out["roots"] = []
        return out
    b = np.cross(u, a)
    A, B = float(a[2]), float(b[2])
    C = float(np.dot(n, u)) * float(u[2])
    R = math.hypot(A, B)
    if abs(C) > R:
        out["roots"] = []
        return out
    delta = math.atan2(B, A)
    core = math.acos(max(-1.0, min(1.0, -C / R)))
    roots = sorted(((delta + core) % (2 * math.pi),
                    (delta - core) % (2 * math.pi)),
                   key=lambda x: min(x, 2 * math.pi - x))
    roots = [r if r <= math.pi else r - 2 * math.pi for r in roots]
    out["roots"] = roots
    return out


def print_analysis(an, lims=None, robot=None):
    n, u = an["n"], an["u"]
    print(f"span {an['span0']*1000:.1f}mm  轴 u=[{', '.join(f'{x:+.3f}' for x in u)}]"
          f"（P_R−P_L，右手定则正向）")
    print(f"件平面法线 n=[{', '.join(f'{x:+.3f}' for x in n)}]  "
          f"倾角 {an['tilt']:.1f}°（距竖直 {90.0 - an['tilt']:.1f}°）")
    if an["dev"] > 15.0:
        print(f"⚠ 双爪前向轴夹角 {an['dev']:.1f}°>15°（夹没对齐/没平贴），"
              "法线取均值继续", file=sys.stderr)
    else:
        print(f"双爪前向轴夹角 {an['dev']:.1f}°")
    if an["roots"]:
        rs = ", ".join(f"{math.degrees(r):+.1f}°" for r in an["roots"])
        print(f"转到竖直候选角（绕 u 右手）：{rs}")
        w1 = np.cross(u, n)
        w1 /= float(np.linalg.norm(w1))       # 假设件体在下坡侧（朝机器人）
        for r in an["roots"]:
            b_end = quat_to_R(axis_quat(u, r)) @ w1
            tag = ("⚠ 会把件体扫向正下方/穿过台面" if b_end[2] < w1[2] - 0.05
                   else "✓ 件体上抬")
            print(f"  根 {math.degrees(r):+.1f}°：若件体在下坡侧，终态指向 "
                  f"z={b_end[2]:+.2f}  {tag}")
    else:
        print("无法转到竖直（法线与轴几何无解——u 接近竖直？）")
    if robot is not None and lims:
        for c in CHAINS:
            names = [f"{c}_joint{i}" for i in range(1, 8)]
            q = np.array(robot.get_joint_positions(joint_names=names), dtype=float)
            ms = [f"j{j+1}:{min(q[j]-lims[c][j][0], lims[c][j][1]-q[j])*1000:.0f}"
                  for j in range(7)]
            print(f"  {c} 静止余量(mrad) {' '.join(ms)}")


def plan_stand(motion, cur0, u, th0, th1, q_start=None, lims=None, margin=None,
               pivot=None, speed_dps=7.5):
    """绕 u 从角 th0 到 th1（rad）规划双臂采样表（零运动）。
    pivot=None：铰链模式——爪位置锁定 cur0[*][0:3]，姿态 = R(u,θ)·q0。
    pivot=O（3D 点）：偏轴模式——转轴平行 u 过 O，爪位置绕 O 走弧线
    P(θ)=O+R(u,θ)·(P0−O)（12-07 实测：轴沿 +n̂ 面外抬 10-15cm 可绕开
    铰链模式 ~47° 的解支墙，全程 65.6° 通）。q_start=续算种子（探程用）。
    返回 (table, q_end, min_margins, fail)。"""
    global LIM_MARGIN
    if margin is not None:
        LIM_MARGIN = margin
    n = max(2, int(math.ceil(abs(th1 - th0) * 57.2957878 / speed_dps * 30)))
    q_prev = {}
    th_prev = {c: th0 for c in CHAINS}
    if q_start is not None:
        for c in CHAINS:
            q_prev[c] = np.array(q_start[c], dtype=float)
    pos0 = {c: cur0[c][0:3].copy() for c in CHAINS}
    quat0 = {c: cur0[c][3:7].copy() for c in CHAINS}
    table = []
    j_step_max = 0.0

    def p_target(c, th):
        if pivot is None:
            return pos0[c]
        return pivot + quat_to_R(axis_quat(u, th)) @ (pos0[c] - pivot)

    for i in range(1, n + 1):
        s = i / n
        s = s * s * (3.0 - 2.0 * s)
        th = th0 + (th1 - th0) * s
        dq = axis_quat(u, th)
        row = {}
        fk_last = {}
        for c in CHAINS:
            tgt = np.concatenate([p_target(c, th), quat_mul(dq, quat0[c])])
            tgt[3:7] /= np.linalg.norm(tgt[3:7])
            if c not in q_prev:
                q, err = ik_exact(motion, c, tgt, None)
                if q is None:
                    return None, None, None, f"{c}@θ={math.degrees(th):.1f}° {err}"
                sols = [q]
            else:
                t_prev = np.concatenate([p_target(c, th_prev[c]), quat_mul(
                    axis_quat(u, th_prev[c]), quat0[c])])
                sols, err = ik_chain(motion, c, t_prev, q_prev[c], tgt,
                                     BISECT_DEPTH)
                if sols is None:
                    # 分支走不通时退回定点精确解（可能只是求解抖动非真翻支）
                    q2, err2 = ik_exact(motion, c, tgt, q_prev[c])
                    if q2 is None:
                        # SDK IK 服务性失败（FAULT，12-10 真机 θ≈39° 实证）
                        # 时用上一拍关节做纯数值续解：弧线每拍仅 ~0.1°，
                        # 上一拍即最优种子；只用 FK 不再碰 IK 服务
                        qn = gn_refine(motion, c, tgt, q_prev[c])
                        if qn is None:
                            return None, None, None, (
                                f"{c}@θ={math.degrees(th):.1f}° "
                                f"{err or err2}（数值续解也不收敛）")
                        print(f"[{c}] @θ={math.degrees(th):.1f}° SDK IK "
                              f"{err or err2} → 上一拍种子数值续解 ✓")
                        q2 = qn
                    sols = [q2]
            sols = polish_sols(motion, c, tgt, sols)
            if sols is None:
                return None, None, None, (
                    f"{c}@θ={math.degrees(th):.1f}° 解不精确且 GN 精化失败")
            for q in sols:
                if c in q_prev:
                    j_step_max = max(j_step_max, float(np.abs(q - q_prev[c]).max()))
                st, fk = motion.forward_kinematics(
                    f"{c}_end_effector_mount_link", "base_link", {c: q.tolist()})
                if st != gm.MotionStatus.SUCCESS:
                    return None, None, None, f"FK 失败 {c}@θ={math.degrees(th):.1f}°"
                fkv = np.array(fk, dtype=float)
                pe = float(np.linalg.norm(fkv[0:3] - p_target(c, th)))
                if pe > POS_TOL:
                    return None, None, None, (
                        f"位置漂移 {c}@θ={math.degrees(th):.1f}°: {pe*1000:.1f}mm")
                if quat_angle(fkv[3:7], tgt[3:7]) > ORI_TOL:
                    return None, None, None, (
                        f"姿态偏差 {c}@θ={math.degrees(th):.1f}°: "
                        f"{math.degrees(quat_angle(fkv[3:7], tgt[3:7])):.2f}°")
                if lims and c in lims:
                    for j, (plb, pub) in enumerate(lims[c]):
                        if not (plb + LIM_MARGIN <= q[j] <= pub - LIM_MARGIN):
                            return None, None, None, (
                                f"限位预检 {c}@θ={math.degrees(th):.1f}°: "
                                f"j{j+1}={q[j]:+.3f} 距限位 <{LIM_MARGIN}rad")
                q_prev[c] = q
                fk_last[c] = fkv[0:3]
            th_prev[c] = th
            row[c] = sols[-1]
        sp = abs(float(np.linalg.norm(fk_last["left_arm"] - fk_last["right_arm"]))
                 - an_span0(pos0))
        if sp > SPAN_TOL:
            return None, None, None, (f"爪距漂移 @θ={math.degrees(th):.1f}°: "
                                      f"{sp*1000:.1f}mm")
        table.append(np.concatenate([row["right_arm"], row["left_arm"]]))
    mg = _min_margins(table, lims) if lims else None
    return table, {c: q_prev[c] for c in CHAINS}, mg, None


def an_span0(pos0):
    return float(np.linalg.norm(pos0["left_arm"] - pos0["right_arm"]))


def _min_margins(table, lims):
    out = {}
    for name, sl in (("right", slice(0, 7)), ("left", slice(7, 14))):
        best = (9e9, -1)
        for row in table:
            for j, (plb, pub) in enumerate(lims[name + "_arm"]):
                m = min(row[sl][j] - plb, pub - row[sl][j])
                if m < best[0]:
                    best = (m, j + 1)
        out[name] = best
    return out


def run(robot, motion, *, angle=None, probe=False, inspect=False, grip=None,
        pivot_d=0.0, pivot_xyz=None, body_side=None, deg_speed=7.5,
        grip_mount=20.5, dip_tol=1e-6, yes=False, dry_run=False, settle=True):
    lims = load_limits()
    an = analyze(motion, grip_mount_deg=grip_mount)
    print_analysis(an, lims, robot if inspect else None)
    u, cur0 = an["u"], an["cur"]
    span0 = an["span0"]

    if inspect:
        print("（--inspect 只读，零运动）")
        return 0

    if an["roots"]:
        phi_auto = an["roots"][0]
    else:
        phi_auto = None
    if body_side is not None and an["roots"]:
        # 安全根选择：件体方向（下坡侧=u×n 假设）全程不下探才算安全
        w1 = np.cross(u, an["n"])
        w1 /= float(np.linalg.norm(w1))
        b = w1 if body_side == "down" else -w1
        b0 = float(b[2])

        def body_safe(r):
            for t in np.linspace(0.125, 1.0, 8):
                # dip_tol：件体方向 z 的允许下陷量（单位向量 z 当量）。悬挂件
                # 从倾斜转铅垂时件体自然下垂 1-2mm（z 当量 ~0.004），零容差会
                # 误杀正确小根、逼选 ±180° 翻转根（12-20 场景1 实证）；
                # scene2 台面俯冲是几十度 dip，远超此容差照样拦。
                if float((quat_to_R(axis_quat(u, r * t)) @ b)[2]) < b0 - dip_tol:
                    return False
            return True

        safe = [r for r in an["roots"] if body_safe(r)]
        if not safe:
            print("✗ 两个候选根都会让件体下探（当前构型无可行安全根），"
                  "请改分段方案或调整站位", file=sys.stderr)
            return 3
        phi = safe[0]
        print(f"[body-side={body_side}] 安全根 {math.degrees(phi):+.1f}°"
              "（件体全程不下探）")
    elif angle is not None:
        phi = math.radians(angle)
    elif phi_auto is not None:
        phi = phi_auto
        warn = "" if (probe or inspect or dry_run) else \
            "（⚠ 未指定 --body-side：此根可能把件体扫向台面下方！）"
        print(f"[auto] 目标角 {math.degrees(phi):+.1f}°（转到平面竖直）{warn}")
    else:
        print("✗ 自动目标角无解，请 --angle 手动指定", file=sys.stderr)
        return 3
    if not (probe or inspect or dry_run) and body_side is None and angle is None:
        print("✗ 真跑必须显式指定 --body-side down|up（件体在夹持线哪侧）"
              "或 --angle（经人工确认的方向）——12-07 空爪实测：自动小角根"
              "会把下坡侧件体扫向台面下方", file=sys.stderr)
        return 3
    if abs(phi) < 1e-3:
        print("目标角 ≈0，无需动作。")
        return 0

    O = None
    if pivot_xyz is not None:
        O = np.asarray(pivot_xyz, dtype=float)   # 显式转轴点（精确逆向用）
    elif pivot_d:
        mid = (cur0["right_arm"][0:3] + cur0["left_arm"][0:3]) / 2.0
        O = mid + an["n"] * pivot_d
        Rm = quat_to_R(axis_quat(u, phi))
        disp = Rm @ (mid - O) + O - mid          # (R−I)·(M−O) 爪中点位移
        print(f"[pivot] 转轴平行 u 抬高 {pivot_d*100:.0f}cm（沿 +n̂ 面外悬空），"
              f"O=[{', '.join(f'{v:+.3f}' for v in O)}]")
        print(f"[pivot] 爪中点将沿弧线位移 ≈ [{', '.join(f'{v*100:+.1f}' for v in disp)}]cm"
              "（立件+朝墙运输合成）")

    if probe:
        print(f"— 转角扫描（10° 分段，守卫 {LIM_MARGIN}rad，零运动）—")
        th0, step = 0.0, math.radians(10.0)
        target = abs(phi)
        sign = 1.0 if phi > 0 else -1.0
        best_mg = None
        while th0 < target - 1e-9:
            th1 = min(th0 + step, target)
            table, q_end, mg, err = plan_stand(motion, cur0, u, 0.0,
                                               sign * th1, lims=lims, pivot=O,
                                               speed_dps=deg_speed)
            if err is not None:
                lo, hi = th0, th1
                for _ in range(4):
                    mid = (lo + hi) / 2.0
                    _, _, mg2, err2 = plan_stand(motion, cur0, u, 0.0,
                                                 sign * mid, lims=lims, pivot=O,
                                                 speed_dps=deg_speed)
                    if err2 is None:
                        lo, mg = mid, mg2
                    else:
                        hi = mid
                if mg is None:
                    print(f"  起步段即不可行（<{math.degrees(hi):.1f}°），"
                          "当前姿态无法开始旋转")
                    print(f"  挡墙原因：{err[:80]}")
                    return 1
                print(f"  {lo*57.2958:5.1f}° ✗（{math.degrees(hi):.1f}° 处不可行）"
                      f"  最后可行档余量 R j{mg['right'][1]}="
                      f"{mg['right'][0]*1000:.0f} / L j{mg['left'][1]}="
                      f"{mg['left'][0]*1000:.0f}mrad")
                print(f"→ 最大可行转角 ≈ {math.degrees(lo):.1f}°（目标 "
                      f"{math.degrees(sign*phi)*sign:.1f}°）")
                print(f"  挡墙原因（最后一次）：{err[:80]}")
                return 0
            best_mg = mg
            print(f"  {th1*57.2958:5.1f}° ✓ 余量 R j{mg['right'][1]}="
                  f"{mg['right'][0]*1000:.0f} / L j{mg['left'][1]}="
                  f"{mg['left'][0]*1000:.0f}mrad", flush=True)
            th0 = th1
        print(f"→ 全程 {math.degrees(phi):+.1f}° 可行（末档余量 R j{best_mg['right'][1]}="
              f"{best_mg['right'][0]*1000:.0f} / L j{best_mg['left'][1]}="
              f"{best_mg['left'][0]*1000:.0f}mrad）")
        return 0

    t0 = time.monotonic()
    table, q_end, mg, err = plan_stand(motion, cur0, u, 0.0, phi, lims=lims,
                                       pivot=O, speed_dps=deg_speed)
    if err is not None:
        print(f"✗ 规划失败：{err}", file=sys.stderr)
        return 1
    n = len(table)
    arr = np.array(table)
    dif = np.abs(np.diff(arr, axis=0))
    spikes = sorted(((float(dif[k, j]), k + 1, j)
                     for k in range(dif.shape[0]) for j in range(dif.shape[1])),
                    reverse=True)[:3]
    spike_s = ", ".join(
        f"#{k}({'R' if j < 7 else 'L'} j{j % 7 + 1}) {v * 1000:.1f}mrad"
        for v, k, j in spikes)
    print(f"\n规划完成（{time.monotonic()-t0:.1f}s，零运动）：")
    print(f"  步进尖峰 top3：{spike_s}"
          + ("（接近 50mrad 步帽=规划内解扭结，抖动可能源于此）"
             if spikes and spikes[0][0] > 0.03 else ""))
    print(f"  绕 span 轴转 {math.degrees(phi):+.1f}° @ {deg_speed:.1f}°/s  "
          f"采样 {n} 点 @30Hz（{n*DT:.1f}s）  末档余量 R j{mg['right'][1]}="
          f"{mg['right'][0]*1000:.0f} / L j{mg['left'][1]}="
          f"{mg['left'][0]*1000:.0f}mrad")
    if dry_run:
        print("dry-run：不运动。")
        return 0
    if not yes:
        input(f"⚠ 双臂将绕偏轴转 {math.degrees(phi):+.1f}°（{n*DT:.1f}s，"
              "爪沿弧线扫掠）。确认无遮挡、急停可及后回车…")
    time.sleep(1.0 if settle else 0.2)
    for ctrl in ("right_arm_pvt_ctrl", "left_arm_pvt_ctrl"):
        robot.acquire_controller(ctrl)
        st = robot.start_controller(ctrl.replace("_pvt_ctrl", ""))
        if st is not None and getattr(st, "value", 0) != 0:
            print(f"✗ {ctrl} start 失败：{st}", file=sys.stderr)
            return 6
    print("下发中…")
    fb, fhandle, errs, t_0 = None, None, [], None
    if not dry_run:
        from datetime import datetime
        log_dir = Path("/home/galbot/holy/logs")
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / f"sync_stand_follow_{datetime.now():%Y%m%d_%H%M%S}.csv"
        fhandle = open(log_path, "w", encoding="utf-8")
        cols = (["i", "t_ms"]
                + [f"cmd{j+1}" for j in range(14)] + [f"act{j+1}" for j in range(14)]
                + [f"err{j+1}" for j in range(14)])
        fhandle.write(",".join(cols) + "\n")
        t_0 = time.perf_counter()

        def fb(i, cmd_row):
            act = np.array(robot.get_joint_positions(joint_names=ARM_NAMES),
                           dtype=float)
            cmd = np.asarray(cmd_row, dtype=float)
            err = cmd - act
            fhandle.write(
                f"{i},{(time.perf_counter()-t_0)*1000:.1f},"
                + ",".join(f"{v:.6f}" for v in cmd) + ","
                + ",".join(f"{v:.6f}" for v in act) + ","
                + ",".join(f"{v:.6f}" for v in err) + "\n")
            errs.append(err)

    try:
        rc = stream_table(robot, table, DT, grip=grip, feedback_cb=fb)
    finally:
        if fhandle is not None:
            fhandle.close()
    if rc:
        print(f"✗ 下发中断 rc={rc}", file=sys.stderr)
        return rc
    if errs:
        e = np.array(errs)
        jmax = e.max(axis=0)
        order = np.argsort(jmax)[::-1][:3]
        med = float(np.median(e))
        print(f"跟随误差日志：{log_path}（{len(e)} 拍，基线中位 {med*1000:.1f}mrad）")
        print("  最大跟随误差 top3：" + ", ".join(
            f"{'R' if j < 7 else 'L'} j{j % 7 + 1} {jmax[j]*1000:.1f}mrad"
            f"@i={int(np.argmax(e[:, j]))}" for j in order))
    time.sleep(0.5)
    # 终检口径=根计算口径：都带安装角补偿——12-18 实证裸法兰量出的
    # 「倾角」恰好=δ=20.5°（件已竖直却被判超差 rc=5 停链）
    fin = analyze(motion, grip_mount_deg=grip_mount)
    dspan = (fin["span0"] - span0) * 1000
    print(f"\n完成。终态：平面倾角 {fin['tilt']:.1f}°（目标竖直=0）  "
          f"span 漂移 {dspan:+.2f}mm  双爪轴夹角 {fin['dev']:.1f}°")
    ok = fin["tilt"] < 3.0 and abs(dspan) <= 5.0
    print("立件 " + ("合格 ✓" if ok else "⚠ 超差，检查"))
    return 0 if ok else 5


def main():
    ap = argparse.ArgumentParser(description="同步立件：绕双爪连线轴定角刚体旋转")
    ap.add_argument("--inspect", action="store_true",
                    help="只读体检（span/轴/法线/倾角/候选角/关节余量），零运动")
    ap.add_argument("--probe", action="store_true",
                    help="转角扫描：10° 分段干跑+二分，报最大可行转角与余量")
    ap.add_argument("--angle", type=float, default=None,
                    help="转角 deg（正=绕 u=P_R−P_L 右手正向；默认自动=转到平面竖直）")
    ap.add_argument("--body-side", choices=["down", "up"], default=None,
                    help="件体在夹持线哪侧（down=下坡侧朝机器人）。安全根自动"
                         "选择=件体全程不下探；真跑未给 --body-side/--angle 会被拒绝")
    ap.add_argument("--deg-speed", type=float, default=7.5,
                    help="旋转角速度 deg/s（默认 7.5；12-07 实测偏快可放慢如 3）")
    ap.add_argument("--pivot-xyz", nargs=3, type=float, default=None,
                    metavar=("X", "Y", "Z"),
                    help="显式转轴点（base_link 米）——精确逆向复走时传入 forward "
                         "打印的 O 值；与 --pivot-offset 互斥（优先）")
    ap.add_argument("--pivot-offset", type=float, default=0.0,
                    help="转轴沿 +n̂ 面外抬高量 m（默认 0=铰链过双爪；12-07 实测"
                         "0.10-0.15 可绕开铰链模式 ~47° 解支墙，全程 65.6° 通，"
                         "爪沿弧线朝墙运输）")
    ap.add_argument("--grip-pct", type=float, default=None,
                    help="旋转全程双爪挤压行程百分比 0-100（优先于 --grip-width）")
    ap.add_argument("--grip-width", type=float, default=None, help="绝对宽度 m")
    ap.add_argument("--grip-speed", type=float, default=0.15, help="爪速度帽 m/s")
    ap.add_argument("--grip-effort", type=float, default=60.0, help="爪夹持力上限 N·m（上限 100）")
    ap.add_argument("--grip-mount", type=float, default=20.5,
                    help="新爪安装角 deg（绕法兰 y 的物理前向偏转，12-10 实测"
                         "20.5；件面法线估计自动修正；0=旧爪行为）")
    ap.add_argument("--dry-run", action="store_true", help="只规划打印，不运动")
    ap.add_argument("--yes", action="store_true", help="跳过回车确认")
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
        if not robot.init(set()):
            print("✗ robot init 失败")
            return 2
        if not motion.init():
            print("✗ motion init 失败（service_motion_plan 没跑？）")
            return 2
        return run(robot, motion, angle=args.angle, probe=args.probe,
                   inspect=args.inspect, grip=grip, pivot_d=args.pivot_offset,
                   pivot_xyz=args.pivot_xyz,
                   body_side=args.body_side, deg_speed=args.deg_speed,
                   grip_mount=args.grip_mount,
                   yes=args.yes, dry_run=args.dry_run)
    finally:
        robot.request_shutdown()
        robot.wait_for_shutdown()
        robot.destroy()


if __name__ == "__main__":
    raise SystemExit(main())
