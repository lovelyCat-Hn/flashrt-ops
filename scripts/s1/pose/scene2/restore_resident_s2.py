"""场景2 复位常驻 worker（2026-12-22）：松爪 → 向中间回退 → 垂直上移 → 复位。

与场景1 restore_resident.py 同构（SDK 会话常驻，按键触发，空闲零指令零
占用），差两处：
  ① 复位目标 pick_2_post（场景2 就绪姿态）
  ② 回退后多一步**刚体垂直上移**（--lift-dist 默认 0.15m）：场景2 初始
     姿态离钣金件很近，直接从中间回退位 restore 会让臂扫过件——先抬升
     让出垂直净空再复位。上移走 kin_local 本地 FK/IK（12-11 对拍 PASS），
     数采/WORKING 两模式通吃，x/y 冻结纯 +z 平移=件在手也合法的刚体动作
     （本脚本时点件已松爪脱手）。

序列（每次触发）：
  ① 松爪（--open-pct 默认 80% 行程，与场景1同款）
  ② 向中间回退：WORKING=retract --dir center（motion FK）；数采=kin_local
     本地向心收拢（restore_resident.center_local 同款）
  ③ 刚体垂直上移 --lift-dist（kin_local 规划，双臂同步单流）
  ④ 复位：双臂 14 关节同步流 + torso SDK 直控 → pick_2_post
     （头/爪档位值不在本 worker 范围；爪已由①张开）

键位：回车/空格/r = 触发   q = 退出   Ctrl-C = 退出
用法（flash_pyrt311 环境）：
  python restore_resident_s2.py              # 常驻
  python restore_resident_s2.py --once       # 触发一次后退出（测试）
  python restore_resident_s2.py --lift-dist 0.10
数采循环：记录→保存→触发复位→摇操侧重新使能→接着摇。
"""
from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

import numpy as np                                                        # noqa: E402
from kin_local import fk, ik_arm, load_limits                             # noqa: E402
from pose_lib import load_lib, restore_arms_stream                        # noqa: E402
from retract_arms_sync import stream_table                                # noqa: E402
from restore_resident import (ARMS, GRIP_CTRLS, TORSO_JOINT, center_local,  # noqa: E402,E501
                              open_grippers, read_key, release_all,
                              restore_torso)


def lift_local(robot, dist):
    """刚体垂直上移（kin_local 数值 IK，双臂同步单流）：x/y 冻结，EE 纯
    +z 平移 dist。模式无关（无 motion 服务依赖）。返回 rc。"""
    lims = load_limits()
    torso_h = float(robot.get_joint_positions(joint_names=[TORSO_JOINT])[0])
    cur_q, ee = {}, {}
    for c in ARMS:
        names = [f"{c}_joint{i}" for i in range(1, 8)]
        q = np.array(robot.get_joint_positions(joint_names=names), dtype=float)
        cur_q[c] = q
        qmap = dict(zip(names, q.tolist()))
        qmap[TORSO_JOINT] = torso_h
        pr, qr = fk(qmap, f"{c}_end_effector_mount_link")
        ee[c] = (pr, qr)
    print(f"[lift-local] 双臂 EE z {ee['right_arm'][0][2]:.3f}/"
          f"{ee['left_arm'][0][2]:.3f} → 垂直上移 {dist*1000:.0f}mm", flush=True)
    n = max(2, int(dist / 0.05 * 30))          # ~50mm/s
    table, seed = [], {c: cur_q[c].copy() for c in ARMS}
    for i in range(1, n + 1):
        dz = dist * i / n
        row = []
        for c in ARMS:
            tgt = ee[c][0] + np.array([0.0, 0.0, dz])
            q, info = ik_arm(tgt, ee[c][1], seed[c], torso_h, c, lims.get(c))
            if q is None:
                print(f"✗ {c} 上移 IK 失败@{dz*1000:.0f}mm：{info}", file=sys.stderr)
                return 1
            row.append(q)
            seed[c] = q
        table.append(np.concatenate([row[0], row[1]]))
    print(f"[lift-local] 规划 {len(table)} 点 @30Hz（{len(table)/30:.1f}s），下发中…",
          flush=True)
    for ctrl in ("right_arm_pvt_ctrl", "left_arm_pvt_ctrl"):
        robot.acquire_controller(ctrl)
        st = robot.start_controller(ctrl.replace("_pvt_ctrl", ""))
        if st is not None and getattr(st, "value", 0) != 0:
            print(f"✗ {ctrl} start 失败：{st}", file=sys.stderr)
            return 6
    rc = stream_table(robot, table, 1.0 / 30.0)
    if rc:
        print(f"✗ 下发中断 rc={rc}", file=sys.stderr)
        return rc
    time.sleep(0.3)
    print("[lift-local] 垂直上移完成 ✓", flush=True)
    return 0


def do_restore(robot, motion, pose, args):
    t0 = time.monotonic()

    # ① 松爪（件应已放稳，松爪即脱手）
    print("─ ① 松爪脱件", flush=True)
    open_grippers(robot, args.open_width)

    # ② 向中间回退（与场景1同款：WORKING=retract center；数采=kin_local）
    if motion is None:
        print("─ ② 数采模式：向中间回退（本地运动学 kin_local）", flush=True)
        rc = center_local(robot, args.center_target)
    else:
        print("─ ② 向中间回退（retract --dir center）", flush=True)
        import retract_arms_sync
        rc = retract_arms_sync.run(robot, motion, move_dir="center",
                                   center_target=args.center_target,
                                   tcp_speed=0.08, yes=True,
                                   lim_margin=args.center_lim_margin,
                                   settle=False)
    if rc != 0:
        print(f"✗ 向中间回退失败 rc={rc}（不执行复位，保持现状）", file=sys.stderr)
        release_all(robot)
        return rc

    # ③ 刚体垂直上移让出净空（初始姿态离钣金件近，直接复位会扫到件）
    if not args.no_lift:
        print("─ ③ 刚体垂直上移让空", flush=True)
        rc = lift_local(robot, args.lift_dist)
        if rc != 0:
            print(f"✗ 垂直上移失败 rc={rc}（不执行复位，保持现状）", file=sys.stderr)
            release_all(robot)
            return rc

    # ④ 复位到 pick_2_post（双臂流 + torso SDK）
    print(f"─ ④ 复位：双臂+躯干 → {args.pose}", flush=True)
    rc = restore_arms_stream(pose, list(ARMS), speed=args.speed, yes=True,
                             robot=robot)
    if rc != 0:
        print(f"✗ 双臂复位失败 rc={rc}", file=sys.stderr)
        release_all(robot)
        return rc
    ok = restore_torso(robot, pose["torso"][0])
    release_all(robot)
    dt = time.monotonic() - t0
    if ok:
        print(f"场景2 复位完成 ✓（{dt:.1f}s）\n", flush=True)
        return 0
    print(f"✗ torso 复位未确认（{dt:.1f}s）\n", flush=True)
    return 5


def print_prompt(args):
    print(f"[s2-worker] 按 回车/空格/r 复位 {args.pose}（松爪 "
          f"{args.open_width*1000:.1f}mm → 中间回退半距 "
          f"{args.center_target*1000:.0f}mm → 上移 "
          f"{args.lift_dist*1000:.0f}mm → 复位），q 退出", flush=True)


def main():
    ap = argparse.ArgumentParser(
        description="场景2 复位常驻 worker（松爪→中间回退→垂直上移→复位）")
    ap.add_argument("--pose", default="pick_2_post", help="复位目标档位（默认 pick_2_post）")
    ap.add_argument("--speed", type=float, default=0.8, help="双臂流关节速度 rad/s（默认 0.8）")
    ap.add_argument("--open-pct", type=float, default=80.0,
                    help="①松爪行程百分比 0-100（默认 80=89.4mm，与场景1同款）")
    ap.add_argument("--center-target", type=float, default=0.20,
                    help="②中间回退目标半距：每爪距装配中点 X m（默认 0.20=终态"
                         "爪距 40cm，与场景1同款）；已在目标内则不动（防碰撞）")
    ap.add_argument("--center-lim-margin", type=float, default=0.05,
                    help="②收拢限位预检保护带 rad（默认 0.05，贴边构型可降 0.02）")
    ap.add_argument("--lift-dist", type=float, default=0.15,
                    help="③垂直上移距离 m（默认 0.15；初始姿态离钣金件近时"
                         "先抬升让空再复位）")
    ap.add_argument("--no-lift", action="store_true", help="跳过③垂直上移")
    ap.add_argument("--once", action="store_true", help="复位一次后退出（测试用）")
    args = ap.parse_args()
    args.open_width = 0.007 + max(0.0, min(100.0, args.open_pct)) / 100.0 * 0.103

    lib = load_lib()
    if args.pose not in lib["poses"]:
        print(f"✗ poses.yaml 缺档位 {args.pose}", file=sys.stderr)
        return 6
    pose = lib["poses"][args.pose]
    if "torso" not in pose:
        print(f"✗ 档位 {args.pose} 缺 torso 段（本 worker 固定双臂+躯干）",
              file=sys.stderr)
        return 6

    from galbot_sdk.s1 import GalbotMotion, GalbotRobot
    robot = GalbotRobot()
    motion = None
    rc = 0
    try:
        if not robot.init(set()):
            print("✗ robot init 失败", file=sys.stderr)
            return 2
        motion = GalbotMotion()
        if not motion.init():
            print("⚠ motion 服务不可用（数采模式）——②中间回退走 kin_local 本地",
                  file=sys.stderr, flush=True)
            motion = None
        print("[s2-worker] 会话就绪（常驻）", flush=True)
        print_prompt(args)
        if args.once:
            rc = do_restore(robot, motion, pose, args)
        else:
            while True:
                k = read_key()
                if k is None:
                    continue
                if k in ("q", "Q", "\x03"):
                    break
                if k in ("\n", "\r", " ", "r", "R"):
                    rc = do_restore(robot, motion, pose, args)
                    print_prompt(args)
    except KeyboardInterrupt:
        print("\n[s2-worker] 退出", file=sys.stderr)
    finally:
        robot.request_shutdown()
        robot.wait_for_shutdown()
        robot.destroy()
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
