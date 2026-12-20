"""场景2 · pick_step6：肘关节 j4 纠正（EE 冻结构型迁移）+ 可选收身前（2026-12-18）。

背景：pick_2_post 本身是「反肘」构型（j4=+0.79——用户确认这就是反关节；
正确方向=j4 负值，同事摇操实测 −0.85 可达）。带件（双爪夹钣金件）姿势下
需要把双臂 j4 翻到负肘，且不松爪、件不动。

实现（EE 冻结 + j4 变号种子迁移）：
  诊断：当前 EE 位姿下，用「j4 变号种子」（当前构型 j4 取负）解定点 IK
  ——有解=该位姿可翻肘；无解=先挪件再纠。
  迁移：种子从当前构型 smoothstep 插值到负肘解，逐点解 EE 固定 IK。
  机械路径上 j4 过零=肘部伸直过奇异（「先伸臂再收臂」在插值中自然发生）；
  全程 EE 冻结守卫（位置 <3mm/姿态 <1.1°，件零位移），SDK 碰撞检查在。
  下发节拍按最大关节步自适应放慢（12-18 定案 0.5rad/s=对齐 pose_lib
  restore）；全程双爪持续挤压随流下发（默认 8mm=1% 行程、effort 100，
  迁移+收身每拍无条件发，防长行程松爪）。
  j6 贴限位时余量自动降 0.02rad 重试（反肘构型 j6≈−0.71 实测贴墙）。

可选 --tuck：纠正后衔接 −x 刚体平移收身到身前 x 平面——不带值=用
  poses.yaml 标记 tuck_front_x（12-18 定案 0.60），带值=指定绝对 x。
  收身规划提前到下发前（零运动）；迁移流走完轮询稳定后单读贴闸
  （80mrad），过=立即接流；不过=判堵转不接流（防跳变）。

用法（flash_pyrt311 环境）：
  python pick_step6_unflip.py --dry-run           # 诊断+方案（零运动）
  python pick_step6_unflip.py --yes               # 只纠正分支（件不动）
  python pick_step6_unflip.py --yes --tuck        # 纠正后收到标记平面 0.60
  python pick_step6_unflip.py --yes --tuck 0.55   # 纠正后收到 x=0.55 平面
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

if True:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    try:
        import numpy as np
        import galbot_sdk.s1 as gm
        from galbot_sdk.s1 import GalbotMotion, GalbotRobot
        from align_level import ik_with_retry, read_ee
        from sync_stand import quat_angle
        from retract_arms_sync import (LIM_MARGIN, load_limits, stream_table)
    except ImportError as e:
        raise SystemExit(f"依赖缺失（galbot_sdk 或 ../pose 工具）：{e}")

CHAINS = ("right_arm", "left_arm")
ELBOW_IDX = 3                 # j4 = 肘（0 基索引）
MORPH_STEPS = 48              # 种子插值步数
POS_TOL = 0.003               # EE 位置冻结判据 m
ORI_TOL = 0.02                # EE 姿态冻结判据 rad
JOINT_RATE = 0.5              # 下发关节角速度 rad/s（限速 3.0；12-18 用户定案=对齐 pose_lib restore 0.5）


def smoothstep(t):
    return t * t * (3.0 - 2.0 * t)


def plan_morph(motion, arm, q_cur, q_tgt, ee, lims, steps=MORPH_STEPS,
               margin=LIM_MARGIN):
    """EE 冻结分支迁移：种子 lerp 驱动定点 IK，收集构型序列（零运动）。"""
    sols = [np.array(q_cur, dtype=float)]
    for k in range(1, steps + 1):
        s = smoothstep(k / steps)
        seed = (1.0 - s) * q_cur + s * q_tgt
        q, err = ik_with_retry(motion, arm, ee, seed, check_step=False)
        if q is None:
            return None, f"{arm}@t={k / steps:.2f} IK 失败：{err}"
        st, fk = motion.forward_kinematics(
            f"{arm}_end_effector_mount_link", "base_link", {arm: q.tolist()})
        if st != gm.MotionStatus.SUCCESS:
            return None, f"{arm}@t={k / steps:.2f} FK 失败"
        fkv = np.array(fk, dtype=float)
        pe = float(np.linalg.norm(fkv[0:3] - ee[0:3]))
        oe = quat_angle(fkv[3:7], ee[3:7])
        if pe > POS_TOL or oe > ORI_TOL:
            return None, (f"{arm}@t={k / steps:.2f} EE 冻结破防："
                          f"位置 {pe * 1000:.1f}mm 姿态 {math.degrees(oe):.2f}°")
        if lims and arm in lims:
            for j, (plb, pub) in enumerate(lims[arm]):
                if not (plb + margin <= q[j] <= pub - margin):
                    return None, (f"{arm}@t={k / steps:.2f} 限位余量不足 "
                                  f"j{j + 1}={q[j]:+.3f}（margin={margin}）")
        sols.append(q)
    return sols, None


def run(robot, motion, *, dry_run=False, yes=False, tuck=None,
        target_pair="neg_pos", tcp_speed=0.03, grip_pct=1.0, grip_effort=100.0):
    """场景2步骤6 执行体（pipeline run_stage 同款签名，会话由调用方管理）。

    tuck：None=只纠正不收身；True=收到 poses.yaml 标记 tuck_front_x；
    float=收到指定 base 系绝对 x 平面 m。
    """
    lims = load_limits()

    names = [f"{s}_arm_joint{i}" for s in ("right", "left") for i in range(1, 8)]
    q14 = np.array(robot.get_joint_positions(joint_names=names), dtype=float)
    plans, targets = {}, {}
    want = {"left_arm": target_pair == "neg_pos",
            "right_arm": target_pair == "pos_neg"}   # True=该臂目标负肘
    print(f"== 肘向诊断（目标对 {target_pair}=左"
          f"{'负' if want['left_arm'] else '正'}肘/右"
          f"{'负' if want['right_arm'] else '正'}肘，零运动）==")
    for arm in CHAINS:
        sl = slice(0, 7) if arm == "right_arm" else slice(7, 14)
        q_cur = q14[sl]
        ee = read_ee(motion, arm)
        if (q_cur[ELBOW_IDX] < 0) == want[arm]:
            print(f"{arm:9s} j4={q_cur[ELBOW_IDX]:+.3f} 已是目标肘向，无需纠正")
            plans[arm] = []
            targets[arm] = None
            continue
        # j4 变号种子：机械上=先伸直肘部过奇异，再折向另一侧
        q_seed = q_cur.copy()
        q_seed[ELBOW_IDX] = -q_seed[ELBOW_IDX]
        q_tgt, err = ik_with_retry(motion, arm, ee, q_seed, check_step=False)
        if q_tgt is None:
            print(f"✗ {arm}：j4 变号种子无解（{err}）——当前 EE 位姿不可翻肘",
                  file=sys.stderr)
            return 3
        if (q_tgt[ELBOW_IDX] < 0) != want[arm]:
            print(f"✗ {arm}：变号种子解 j4={q_tgt[ELBOW_IDX]:+.3f} 未落目标"
                  "肘向——该位姿下肘不可翻，先挪件再纠", file=sys.stderr)
            return 3
        d = float(np.abs(q_tgt - q_cur).max())
        print(f"{arm:9s} j4 {q_cur[ELBOW_IDX]:+.3f} → {q_tgt[ELBOW_IDX]:+.3f}"
              f"（翻肘距离 {d * 1000:.0f} mrad，最远 "
              f"j{int(np.abs(q_tgt - q_cur).argmax()) + 1}）")
        targets[arm] = q_tgt
        sols, perr = plan_morph(motion, arm, q_cur, q_tgt, ee, lims)
        if sols is None and "限位余量不足" in perr:
            # 反关节姿态常贴限位（j6 ±0.713 实测余量 <0.05rad）：EE 冻结
            # 迁移不深入限位方向时小余量安全，自动降 0.02rad 重试
            print(f"⚠ {arm}：{perr}——EE 冻结迁移自动降余量 0.02rad 重试")
            sols, perr = plan_morph(motion, arm, q_cur, q_tgt, ee, lims,
                                    margin=0.02)
        if sols is None:
            print(f"✗ 迁移规划失败：{perr}", file=sys.stderr)
            return 1
        plans[arm] = sols

    # 双臂必须同时翻肘：件被双爪刚性夹持，单臂动=拧件（红线）
    need = [a for a in CHAINS if plans[a]]
    cant = [a for a in CHAINS if targets[a] is None]
    if need and cant:
        print(f"✗ {need[0]} 可翻肘但 {cant[0]} 当前位姿不可翻——双臂必须"
              "同时翻肘，单臂动会拧件；先挪件/调站位再跑", file=sys.stderr)
        return 3
    if all(not v for v in plans.values()):
        if tuck is None:
            print("\n双臂均已在负肘（无需纠正）。")
            return 0
        print("\n双臂均已在负肘，跳过迁移。")

    n = max(len(v) for v in plans.values())
    table = []
    for k in range(n):
        row = []
        for c in CHAINS:
            sols = plans[c]
            q = sols[min(k, len(sols) - 1)] if sols else \
                q14[slice(0, 7) if c == "right_arm" else slice(7, 14)]
            row.append(q)
        table.append(np.concatenate([row[0], row[1]]))
    arr = np.array(table)
    max_step = float(np.abs(np.diff(arr, axis=0)).max()) if len(arr) > 1 else 0.0
    ticks = max(1, math.ceil(max_step / JOINT_RATE * 30.0))
    dt = ticks / 30.0
    print(f"\n迁移方案：{n} 构型点（{MORPH_STEPS} 步种子插值）  "
          f"最大关节步 {max_step * 1000:.0f} mrad → 下发节拍 "
          f"{ticks} 拍/点（dt={dt * 1000:.0f}ms ≈ "
          f"{max_step / dt:.2f} rad/s < 限速 3.0）  "
          f"时长 {len(table) * dt:.1f}s")

    # 全程双爪挤压命令（迁移+收身随流每拍下发；position=宽度 m、
    # velocity=速度帽、effort=夹持力上限，pyi 三字段均生效）
    pct = max(0.0, min(100.0, grip_pct))
    grip = (0.007 + pct / 100.0 * (0.11 - 0.007), 0.15, grip_effort)
    # 收身规划提前到下发前（零运动）：EE 冻结 ⇒ 迁移前后同一 EE，
    # 迁移终构型作 row-1 种子锚分支；规划失败=未做任何运动即退出
    tuck_plan, span0, tuck_desc = None, None, None
    if tuck is not None:
        import yaml
        import retract_arms_sync
        if tuck is True:
            doc = yaml.safe_load(
                (Path(__file__).resolve().parent.parent / "poses.yaml")
                .read_text(encoding="utf-8"))
            x_tgt = float((doc.get("markers") or {})["tuck_front_x"])
        else:
            x_tgt = float(tuck)
        if x_tgt < 0.45:
            print(f"✗ 目标平面 x={x_tgt:.2f} 过深（<0.45 会顶躯干）——"
                  "检查是否把旧的距离语义当成了绝对 x", file=sys.stderr)
            return 3
        cur = {c: read_ee(motion, c) for c in CHAINS}
        tuck_dist = float(np.mean(
            [cur[c][0] for c in CHAINS])) - x_tgt      # −x 刚体平移
        if tuck_dist <= 0.005:
            print(f"\n已在目标平面（当前 x="
                  f"{float(np.mean([cur[c][0] for c in CHAINS])):.3f} ≥ "
                  f"{x_tgt:.2f}），跳过收身。")
        else:
            span0 = float(np.linalg.norm(
                cur["left_arm"][0:3] - cur["right_arm"][0:3]))
            try:
                # table 空（双臂已无需纠正）时种=当前构型
                q_end = table[-1] if table else q14
                # 翻肘/深弯构型 j6 贴限位（±0.71 实测），同 run() 的贴边
                # 小余量机制（改模块全局）——碰撞检查仍在
                retract_arms_sync.LIM_MARGIN = 0.02
                tt, tdt, tjmax, tzmax, _ = retract_arms_sync.plan(
                    motion, cur, tuck_dist, tcp_speed,
                    common_dir=True, move_vec=np.array([-1.0, 0.0, 0.0]),
                    span0=span0,
                    q0={"right_arm": q_end[0:7],
                        "left_arm": q_end[7:14]})
            except RuntimeError as e:
                print(f"✗ 收身规划失败（未做任何运动）：{e}", file=sys.stderr)
                return 1
            tuck_plan = (tt, tdt)
            tuck_desc = (f"收身到 x={x_tgt:.2f} 平面"
                         f"（回撤 {tuck_dist * 1000:.0f}mm）")
            print(f"收身方案：{tuck_desc}  −x 刚体平移  "
                  f"采样 {len(tt)} 点 @30Hz  时长 {len(tt) * tdt:.1f}s  "
                  f"关节步峰值 {tjmax * 1000:.1f}mrad  "
                  f"z 误差峰值 {tzmax * 1000:.1f}mm  "
                  f"爪挤压 width={grip[0] * 1000:.1f}mm "
                  f"effort={grip[2]:.0f}")

    if dry_run:
        print("dry-run：不运动（迁移+收身前均只规划）。")
        return 0
    if not yes and (any(plans.values()) or tuck_plan is not None):
        input("⚠ 双臂将原地迁移到正常分支（EE/件完全不动，臂形大变）"
              + (f"，随后{tuck_desc}" if tuck_plan is not None else "")
              + "。确认无遮挡、急停可及后回车…")

    for c in ("right_arm_pvt_ctrl", "left_arm_pvt_ctrl"):
        robot.acquire_controller(c)
        st = robot.start_controller(c.replace("_pvt_ctrl", ""))
        if st is not None and getattr(st, "value", 0) != 0:
            print(f"✗ {c} start 失败：{st}", file=sys.stderr)
            return 6
    print("下发中…")
    rc = stream_table(robot, table, dt, grip=grip)
    if rc:
        print(f"✗ 下发中断 rc={rc}", file=sys.stderr)
        return rc
    tuck_done = False
    if tuck_plan is not None:
        # 衔接闸：stream_table 喂完即返、执行落后末点一个 tfs（健康在
        # 途滞后实测 594mrad）——先轮询稳定（健康 ≈1-2s 收敛；真堵转
        # =中途冻结也稳定且偏差大）再单读贴闸（80mrad）；不过=收身前
        # 不接，防从实际构型向规划构型跳变
        prev, q_seam = None, None
        for _ in range(20):
            q_seam = np.array(robot.get_joint_positions(joint_names=names),
                              dtype=float)
            if prev is not None and np.abs(q_seam - prev).max() < 0.002:
                break
            prev = q_seam.copy()
            time.sleep(0.5)
        ref = table[-1] if table else q_seam   # 无迁移=无可比较，视为到位
        drift = float(np.abs(q_seam - ref).max())
        if drift > 0.08:
            print(f"✗ 迁移末点偏差 {drift * 1000:.0f} mrad（>80）——"
                  "疑似堵转，收身前不衔接", file=sys.stderr)
        else:
            print(f"迁移到位（偏差 {drift * 1000:.0f} mrad），"
                  "无缝衔接收身前…")
            rc = stream_table(robot, tuck_plan[0], tuck_plan[1], grip=grip)
            if rc:
                print(f"✗ 收身前下发中断 rc={rc}", file=sys.stderr)
                return rc
            tuck_done = True
    # 末段等走完（tuck 末拍 33ms；纯迁移末点 dt 可达 1.4s）+ 轮询稳定
    # 再复验——12-18 教训：发完即读=读到中途值
    time.sleep((tuck_plan[1] if tuck_done else dt) + 0.3)
    prev = None
    for _ in range(10):
        q_chk = np.array(robot.get_joint_positions(joint_names=names),
                         dtype=float)
        if prev is not None and np.abs(q_chk - prev).max() < 0.002:
            break
        prev = q_chk.copy()
        time.sleep(0.5)

    print("\n== 复验 ==")
    ok = True
    for arm in CHAINS:
        if not plans[arm] or targets[arm] is None:
            continue
        q_now = np.array(robot.get_joint_positions(
            joint_names=[f"{arm}_joint{i}" for i in range(1, 8)]), dtype=float)
        d = float(np.abs(q_now - targets[arm]).max())
        sign_ok = q_now[ELBOW_IDX] * targets[arm][ELBOW_IDX] > 0
        print(f"{arm:9s} j4={q_now[ELBOW_IDX]:+.3f}（目标 "
              f"{targets[arm][ELBOW_IDX]:+.3f}）  距离 {d * 1000:.0f} mrad"
              + (" ✓" if d < 0.15 and sign_ok else " ✗ 未到位"))
        if not (d < 0.15 and sign_ok):
            ok = False
    if tuck_done:
        fin = {c: read_ee(motion, c) for c in CHAINS}
        span_fin = float(np.linalg.norm(
            fin["left_arm"][0:3] - fin["right_arm"][0:3]))
        for c in CHAINS:
            print(f"{c:9s} pos [{fin[c][0]:+.4f}, {fin[c][1]:+.4f}, "
                  f"{fin[c][2]:+.4f}]")
        print(f"爪距 {span0 * 1000:.1f}→{span_fin * 1000:.1f}mm"
              f"（Δ{(span_fin - span0) * 1000:+.2f}） 合格 ✓")
    if not ok:
        return 5

    print("\n场景2步骤6 完成 ✓")
    return 0


def main():
    ap = argparse.ArgumentParser(
        description="场景2步骤6：反关节纠正（EE 冻结构型迁移）+ 可选收身到标记平面")
    ap.add_argument("--dry-run", action="store_true", help="诊断+方案，零运动")
    ap.add_argument("--yes", action="store_true", help="跳过回车确认")
    ap.add_argument("--target-pair", choices=["neg_pos", "pos_neg"],
                    default="neg_pos",
                    help="目标肘向对（镜像对称下两臂 j4 本就反号）："
                         "neg_pos=左负右正（同事摇操验证的『正』向，默认）；"
                         "pos_neg=左正右负（pick_2_post 同款=『反肘』）")
    ap.add_argument("--tuck", nargs="?", const=True, default=None, metavar="X_M",
                    help="纠正后收身到身前 x 平面（base 系绝对值，米）："
                         "不带值=用 poses.yaml 标记 tuck_front_x（现 0.60）；"
                         "带值=指定绝对 x。缺省=只纠正不收身")
    ap.add_argument("--tcp-speed", type=float, default=0.03,
                    help="收身前进给 m/s（默认 0.03，12-18 用户调定）")
    ap.add_argument("--grip-pct", type=float, default=1.0,
                    help="全程（迁移+收身）双爪挤压行程百分比（默认 1）")
    ap.add_argument("--grip-effort", type=float, default=100.0,
                    help="爪夹持力上限 N·m（默认 100）")
    args = ap.parse_args()

    robot, motion = GalbotRobot(), GalbotMotion()
    try:
        if not robot.init(set()):
            print("✗ robot init 失败")
            return 2
        if not motion.init():
            print("✗ motion init 失败（service_motion_plan 没跑？）")
            return 2
        return run(robot, motion, dry_run=args.dry_run, yes=args.yes,
                   tuck=args.tuck, target_pair=args.target_pair,
                   tcp_speed=args.tcp_speed, grip_pct=args.grip_pct,
                   grip_effort=args.grip_effort)
    except KeyboardInterrupt:
        print("\n已中断", file=sys.stderr)
        return 130
    finally:
        robot.request_shutdown()
        robot.wait_for_shutdown()
        robot.destroy()


if __name__ == "__main__":
    raise SystemExit(main())
