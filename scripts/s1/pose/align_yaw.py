"""第一步·朝向对齐（2026-12-02 定稿，带件首选）：match 默认——只动开口轴
偏差大的爪，偏差小的爪冻结为参考；动爪开口轴（夹爪 y 轴=用户视觉朝向）
对齐到基准爪的开口轴朝向（终态双爪平行=件两端零拧），带夹取点弧补偿
（接触点钉死，不把件从对面爪里撬出）。

match（默认）：目标=基准爪当前开口轴朝向（相对对齐）。冻结判据=开口轴
偏离 ±y 水平较小者（12-02 修订：旧版仰角误差 vs pick_1_warm 的尺子会选
错基准爪）。⚠ 目标不可用绝对 ±y：带件时终态两爪不平行=件残留拧转
（12-02 实测复盘）；绝对 ±y 只适用于合爪前空手阶段（--mode lateral）。
lateral：双爪各自转 ±y 水平（空手用——双爪同动带件会卡死）。
axis/mirror/central：历史模式。

用法（PYTHONPATH=/data/galbot/lib flash_pyrt311）：
  python align_yaw.py --dry-run   # 打印两爪开口轴偏差/旋转方案
  python align_yaw.py             # 执行（回车确认）
也可被 pose_prep.py 链式调用（run()，共用同一 SDK 会话）。
"""
from __future__ import annotations

import argparse
import json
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
    from retract_arms_sync import stream_table
except ImportError as e:
    raise SystemExit(f"依赖缺失（galbot_sdk 或同目录 align_level）：{e}")

POSES = Path(__file__).resolve().parent / "poses.yaml"
REF_POSE = "pick_1_warm"
HZ = 30.0
POS_TOL = 0.002       # 位置锁死判据 m
JOINT_STEP_CAP = 0.05
LOG_DIR = Path(__file__).resolve().parent / "logs"


def log_run(rec):
    """追加一条 JSON 行到 logs/align_yaw.jsonl（动前/动后姿态+决策+结果）。"""
    try:
        LOG_DIR.mkdir(exist_ok=True)
        rec["ts"] = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(LOG_DIR / "align_yaw.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception as exc:
        print(f"⚠ 日志写入失败：{exc}", file=sys.stderr)


def quat_mul(qa, qb):
    """四元数积（先施 qb，再施 qa），(x,y,z,w) 约定。"""
    xa, ya, za, wa = qa
    xb, yb, zb, wb = qb
    return np.array([
        wa*xb + xa*wb + ya*zb - za*yb,
        wa*yb - xa*zb + ya*wb + za*xb,
        wa*zb + xa*yb - ya*xb + za*wb,
        wa*wb - xa*xb - ya*yb - za*zb])


def quat_to_R(q):
    x, y, z, w = q
    n = math.sqrt(x*x + y*y + z*z + w*w)
    x, y, z, w = x/n, y/n, z/n, w/n
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w),   1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w),   2*(y*z+x*w),   1-2*(x*x+y*y)]])


def yaw_elev(q):
    R = quat_to_R(q)
    return math.degrees(math.atan2(R[1, 0], R[0, 0])), \
           math.degrees(math.asin(max(-1, min(1, R[2, 0]))))


def norm180(a):
    while a > 180:
        a -= 360
    while a < -180:
        a += 360
    return a


def run(robot, motion, *, mode="match", samples=30, yes=False, dry_run=False, grip=None,
        contact_offset=0.0, settle=True):
    """单阶段执行（pose_prep 链式调用入口）：不 init/shutdown，调用方管理生命周期。
    grip=(width, speed, effort) 时运动全程双爪按该宽度同批下发（保持挤压防滑）。
    contact_offset=0（默认，12-02 用户定案）：EE 原点锁死=两末端空间距离恒定；
    >0 时启用夹取点弧补偿（EE 反向绕钉死的夹取点走弧——夹取点不动但
    末端原点距离会变，二者不可兼得，取舍见 --contact-offset）。"""
    n = max(2, samples)
    rec = {"mode": mode, "contact_offset": contact_offset,
           "grip": None if grip is None else list(grip), "before": None, "rc": None}
    try:
        time.sleep(1.0 if settle else 0.2)

        ee, yaws, elevs, errs = {}, {}, {}, {}
        legacy = mode in ("mirror", "central")
        ref_joints = None
        if legacy:
            ref_joints = yaml.safe_load(POSES.read_text(encoding="utf-8"))["poses"][REF_POSE]
        for c in ("right_arm", "left_arm"):
            ee[c] = read_ee(motion, c)
            yaws[c], elevs[c] = yaw_elev(ee[c][3:7])
            err_s = ""
            if legacy:
                st, fk = motion.forward_kinematics(
                    f"{c}_end_effector_mount_link", "base_link", {c: ref_joints[c]})
                if st != gm.MotionStatus.SUCCESS:
                    raise RuntimeError(f"{c} 基准 FK 失败")
                _, elev_ref = yaw_elev(np.array(fk, dtype=float)[3:7])
                errs[c] = abs(elevs[c] - elev_ref)
                err_s = f"（warm 仰角误差 {errs[c]:+.1f}°）"
            print(f"{c:9s} yaw={yaws[c]:+.1f}°  仰角={elevs[c]:+.1f}°{err_s}  "
                  f"pos [{', '.join(f'{v:+.4f}' for v in ee[c][0:3])}]")

        theta = perp = None
        dev = None
        ay_yaw = {}   # 开口轴（夹爪 y 轴=用户视觉朝向）
        for c in ("right_arm", "left_arm"):
            qn = ee[c][3:7] / np.linalg.norm(ee[c][3:7])
            ayv = quat_to_R(qn)[:, 1]
            ay_yaw[c] = math.degrees(math.atan2(ayv[1], ayv[0]))
        dev_lat = {}  # 开口轴偏离 ±y 水平线（折到 ±90°，带符号）
        for c in ("right_arm", "left_arm"):
            d = norm180(ay_yaw[c] - 90.0)
            dev_lat[c] = norm180(d - 180.0) if abs(d) > 90 else d
        if mode == "axis":
            dxy = ee["left_arm"][0:2] - ee["right_arm"][0:2]
            if float(np.linalg.norm(dxy)) < 0.10:
                print("✗ 两末端距离过近，连线轴无法定义", file=sys.stderr)
                return 3
            theta = math.degrees(math.atan2(float(dxy[1]), float(dxy[0])))
            perp = norm180(theta - 90.0)
            dev = {}   # 各爪朝向相对 ⊥ 连线方向的偏差（折到 ±90°，带符号）
            for c in ("right_arm", "left_arm"):
                d = norm180(yaws[c] - perp)
                dev[c] = norm180(d - 180.0) if abs(d) > 90 else d
            fixed = min(dev, key=lambda c: abs(dev[c]))   # 偏差小者冻结
        elif mode == "match":
            fixed = min(dev_lat, key=lambda c: abs(dev_lat[c]))  # 开口轴偏差小者冻结
        else:
            fixed = min(errs, key=errs.get)               # 仰角误差小者冻结（mirror/central 旧口径）
        moving = "left_arm" if fixed == "right_arm" else "right_arm"
        if mode == "match":
            # 动爪对齐到基准爪当前开口轴朝向（终态双爪平行=件两端零拧）；
            # 绝对 ±y 目标会让终态两爪不平行=件残留拧转（12-02 带件实测复盘）
            target_yaw = norm180(ay_yaw[fixed])
            delta = norm180(target_yaw - ay_yaw[moving])
        elif mode == "axis":
            # ⊥ 连线方向取与当前 yaw 最近的代表（避免 180° 翻转）
            alt = norm180(perp + 180.0)
            target_yaw = min((perp, alt), key=lambda t: abs(norm180(t - yaws[moving])))
            delta = norm180(target_yaw - yaws[moving])
        elif mode == "mirror":
            target_yaw = norm180(-yaws[fixed])
            delta = norm180(target_yaw - yaws[moving])
        else:
            target_yaw = norm180(yaws[fixed] + 180.0)   # 中心对称：向量严格相反
            delta = norm180(target_yaw - yaws[moving])
        # 大角度自转自动加密采样（~1°/点，30Hz 下腕速 ≈30°/s）
        n = max(n, int(abs(delta)) + 1)
        if mode == "match":
            print(f"\n模式 = match（目标=基准爪开口轴朝向，终态双爪平行件零拧）"
                  f"  基准爪 = {fixed}（开口轴偏差 {dev_lat[fixed]:+.2f}°，"
                  f"yaw {ay_yaw[fixed]:+.1f}°，冻结）")
            print(f"动爪   = {moving}  开口轴偏差 {dev_lat[moving]:+.2f}°"
                  f"  yaw {ay_yaw[moving]:+.1f}° → {target_yaw:+.1f}°  原地自转 {delta:+.1f}°")
        elif mode == "axis":
            print(f"\n模式 = axis（对称轴=两末端连线 θ={theta:+.1f}°，⊥目标 {perp:+.1f}°）"
                  f"  基准爪 = {fixed}（⊥轴偏差 {dev[fixed]:+.2f}°，冻结）")
            print(f"动爪   = {moving}  ⊥轴偏差 {dev[moving]:+.2f}°"
                  f"  yaw {yaws[moving]:+.1f}° → {target_yaw:+.1f}°  原地自转 {delta:+.1f}°")
        else:
            print(f"\n模式 = {mode}  基准爪 = {fixed}（yaw {yaws[fixed]:+.1f}°，冻结）")
            print(f"动爪   = {moving}  yaw {yaws[moving]:+.1f}° → 目标 {target_yaw:+.1f}°"
                  f"  原地自转 {delta:+.1f}°")

        # 动前快照（含关节值，日志用；fixed_q 复用同一次读取）
        names_all = [f"right_arm_joint{i}" for i in range(1, 8)] + \
                    [f"left_arm_joint{i}" for i in range(1, 8)]
        q14 = list(robot.get_joint_positions(joint_names=names_all))
        rec["before"] = {c: {"pos": [round(float(v), 5) for v in ee[c][0:3]],
                             "x_yaw": round(yaws[c], 2), "x_elev": round(elevs[c], 2),
                             "open_yaw": round(ay_yaw[c], 2),
                             "open_dev_lat": round(dev_lat[c], 2)}
                         for c in ("right_arm", "left_arm")}
        rec["joints"] = [round(v, 5) for v in q14]
        rec["fixed"], rec["moving"] = fixed, moving
        rec["delta"] = round(delta, 3)
        rec["target_yaw"] = round(target_yaw, 3)

        if abs(delta) < 0.5:
            print("已对齐（<0.5°），无需动作。")
            rec["rc"] = 0
            rec["note"] = "已对齐"
            log_run(rec)
            return 0

        # 固定臂 7 关节实值（下发表的恒值段）
        fixed_q = np.array(q14[7:] if fixed == "left_arm" else q14[:7])

        # 夹取点弧补偿（带件防甩尾，12-02）：接触点 = EE + R·tcp_offset（法兰系
        # 三维偏移，poses.yaml 顶层 tcp_offset 每爪配置——用户量"法兰原点到实际
        # 夹持中心"填入；contact_offset 为其 y 向实验叠加量）。原地转 yaw 时接触
        # 点本会扫弧撬件；令 EE 反向绕"钉死的接触点"走弧，接触点全程不动。
        sgn = 1.0 if moving == "right_arm" else -1.0
        tcp = {"right_arm": [0.0, 0.0, 0.0], "left_arm": [0.0, 0.0, 0.0]}
        try:
            t = yaml.safe_load(POSES.read_text(encoding="utf-8")).get("tcp_offset") or {}
            for c in ("right_arm", "left_arm"):
                if c in t:
                    tcp[c] = [float(v) for v in list(t[c])[:3]]
        except Exception:
            pass
        r_loc = np.array(tcp[moving][:3], dtype=float)
        r_loc[1] += sgn * contact_offset
        P_c = ee[moving][0:3] + quat_to_R(ee[moving][3:7]) @ r_loc
        rec["tcp_loc_mm"] = [round(float(v) * 1000, 1) for v in r_loc]
        if np.linalg.norm(r_loc) > 1e-6:
            print(f"TCP 偏移（法兰系 mm）= [{r_loc[0]*1000:.0f}, {r_loc[1]*1000:.0f}, "
                  f"{r_loc[2]*1000:.0f}]  接触点按此模型钉死")
            print(f"EE 原点反向绕接触点走弧 ~{np.linalg.norm(r_loc) * abs(math.radians(delta)) * 1000:.0f}mm"
                  f"（接触点全程不动，两末端原点距离会变）")
        elif contact_offset > 0:
            print(f"夹取点弧补偿：d={contact_offset*1000:.0f}mm  EE 将反向绕接触点走 "
                  f"~{contact_offset * abs(math.radians(delta)) * 1000:.0f}mm 小弧"
                  f"（接触点钉死，末端原点距离会变）")
        else:
            print("EE 原点锁死：位置零位移，两末端空间距离恒定（接触点补偿未启用）")

        q_prev, samples_tab = {}, []
        pos_err_max, j_step_max = 0.0, 0.0
        for i in range(1, n + 1):
            t = i / n
            ang = math.radians(delta) * t
            qz = np.array([0.0, 0.0, math.sin(ang/2), math.cos(ang/2)])   # 绕世界 z 轴
            q_t = quat_mul(qz, ee[moving][3:7])
            q_t = q_t / np.linalg.norm(q_t)
            pos_t = P_c - quat_to_R(q_t) @ r_loc          # EE 反向绕接触点补偿走弧
            tgt = np.concatenate([pos_t, q_t])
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
            pe = float(np.linalg.norm(fkv[0:3] - tgt[0:3]))   # 目标跟踪误差（补偿模式下 EE 本应移动）
            pos_err_max = max(pos_err_max, pe)
            if pe > POS_TOL:
                raise RuntimeError(f"位置跟踪误差 {moving}@t={t:.2f}: {pe*1000:.1f}mm")
            q_prev[moving] = q
            mv = [float(v) for v in q]
            fx = [float(v) for v in fixed_q]
            samples_tab.append(np.array([*mv, *fx]) if moving == "right_arm"
                               else np.array([*fx, *mv]))

        print(f"规划完成：{n} 点 @30Hz（{n/30:.1f}s）  "
              f"位置跟踪误差峰值 {pos_err_max*1000:.2f}mm  关节步峰值 {j_step_max*1000:.1f}mrad")

        if dry_run:
            print("dry-run：不运动。")
            rec["rc"] = 0
            rec["note"] = "dry-run"
            log_run(rec)
            return 0
        if not yes:
            input(f"\n⚠ {moving} 将自转 {delta:+.1f}°（带夹取点补偿弧，接触点钉死）。"
                  "确认后回车…")

        # 使能两臂 PVT 控制器（未 start 时指令被受理但不执行）
        for c in ("right_arm", "left_arm"):
            st_a = robot.acquire_controller(f"{c}_pvt_ctrl")
            st_s = robot.start_controller(c)
            print(f"[ctrl] {c}: acquire={st_a} start={st_s}")
            if st_s != gm.ControlStatus.SUCCESS:
                print(f"✗ {c} start 失败，中止（可跑 mission/probe_ctrl_state.py 诊断）",
                      file=sys.stderr)
                return 6

        print("下发中…")
        rc = stream_table(robot, samples_tab, 1.0 / HZ, grip=grip)
        if rc:
            return rc
        time.sleep(0.3)
        time.sleep(0.3)
        fin = read_ee(motion, moving)
        fin_q = fin[3:7] / np.linalg.norm(fin[3:7])
        if mode == "match":
            ayv = quat_to_R(fin_q)[:, 1]              # match 残差按开口轴口径
            fin_yaw = math.degrees(math.atan2(ayv[1], ayv[0]))
        else:
            fin_yaw, _ = yaw_elev(fin[3:7])
        fin_ayv = quat_to_R(fin_q)[:, 1]
        fin_open = math.degrees(math.atan2(fin_ayv[1], fin_ayv[0]))
        c_drift = float(np.linalg.norm(fin[0:3] + quat_to_R(fin_q) @ r_loc - P_c)) * 1000
        drift = float(np.linalg.norm(fin[0:3] - ee[moving][0:3])) * 1000
        comp_s = (f"（含补偿弧）  夹取点漂移 {c_drift:.2f}mm" if contact_offset > 0
                  else "")
        print(f"完成：{moving} yaw {fin_yaw:+.1f}°（目标 {target_yaw:+.1f}°，"
              f"残差 {norm180(fin_yaw - target_yaw):+.2f}°）  位置漂移 {drift:.2f}mm{comp_s}")
        rec["after"] = {moving: {"pos": [round(float(v), 5) for v in fin[0:3]],
                                 "x_yaw": round(fin_yaw, 2),
                                 "open_yaw": round(fin_open, 2)}}
        rec["residual_deg"] = round(norm180(fin_yaw - target_yaw), 2)
        rec["c_drift_mm"] = round(c_drift, 3)
        rec["ee_drift_mm"] = round(drift, 3)
        rec["rc"] = 0
        log_run(rec)
        return 0
    except KeyboardInterrupt:
        print("\n已中断", file=sys.stderr)
        rec["rc"] = 130
        log_run(rec)
        return 130
    except Exception as exc:
        print(f"朝向对齐失败：{exc}", file=sys.stderr)
        rec["rc"] = 1
        rec["error"] = str(exc)
        log_run(rec)
        return 1


def main():
    ap = argparse.ArgumentParser(description="朝向对齐：match（带件默认）/lateral/axis/mirror/central")
    ap.add_argument("--mode", choices=["match", "lateral", "axis", "mirror", "central"],
                    default="match",
                    help="match= 只动开口轴偏差大的爪（偏差小者冻结），目标=±y 向水平"
                         "绝对标准，带夹取点弧补偿（带件首选，12-02 定稿）；"
                         "lateral= 双爪各自转 ±y 水平（空手用——双爪同动带件会卡死）；"
                         "axis= 两爪都转到⊥两末端连线；mirror= 机器人轴镜像（旧）；"
                         "central= 180° 反向（弃用）")
    ap.add_argument("--samples", type=int, default=30, help="插值点数（默认 30=1s @30Hz）")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--contact-offset", type=float, default=0.0,
                    help="0=EE 原点锁死（默认：两末端空间距离恒定）；"
                         ">0=在 poses.yaml 的 tcp_offset 基础上沿开口方向叠加实验偏距 m"
                         "（接触点钉死但末端原点距离会变）")
    ap.add_argument("--grip-pct", type=float, default=None,
                    help="对齐全程双爪挤压，行程百分比 0-100（0%%=全闭 7mm；防滑）")
    ap.add_argument("--grip-width", type=float, default=None,
                    help="同 --grip-pct 但绝对宽度 m（0.007–0.11）")
    ap.add_argument("--grip-speed", type=float, default=0.15, help="爪速度帽 m/s（默认 0.15）")
    ap.add_argument("--grip-effort", type=float, default=10.0, help="爪夹持力上限 N·m（上限 100）")
    args = ap.parse_args()

    if args.mode == "lateral":
        # 预抓取绝对对齐（草稿图 12-02 定稿）：开口轴→±y 水平，双爪各自小修。
        # 委托 sync_rotate.run（其第②段即同款逻辑；函数级 import 避免循环依赖）。
        import sync_rotate
        robot, motion = GalbotRobot(), GalbotMotion()
        try:
            if not robot.init(set()) or not motion.init():
                print("✗ init 失败"); return 2
            return sync_rotate.run(robot, motion, samples=args.samples,
                                   yes=args.yes, dry_run=args.dry_run)
        finally:
            robot.request_shutdown()
            robot.wait_for_shutdown()
            robot.destroy()

    grip = None
    if args.grip_pct is not None:
        pct = max(0.0, min(100.0, args.grip_pct))
        grip = (0.007 + pct / 100.0 * (0.11 - 0.007), args.grip_speed, args.grip_effort)
    elif args.grip_width is not None:
        grip = (args.grip_width, args.grip_speed, args.grip_effort)

    robot, motion = GalbotRobot(), GalbotMotion()
    try:
        if not robot.init(set()) or not motion.init():
            print("✗ init 失败"); return 2
        return run(robot, motion, mode=args.mode, samples=args.samples,
                   yes=args.yes, dry_run=args.dry_run,
                   contact_offset=args.contact_offset, grip=grip)
    finally:
        robot.request_shutdown()
        robot.wait_for_shutdown()
        robot.destroy()


if __name__ == "__main__":
    raise SystemExit(main())
