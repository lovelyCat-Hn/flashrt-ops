"""复位常驻 worker（2026-12-04）：SDK 会话常驻，按键触发脱件+复位。

数采人员摇操结束后免冷启动一键复位。按键触发序列：
  预① 同步张开双爪（默认 80% 行程=89.4mm，--open-pct 调）
  预② 双臂各向装配中点收拢到半距 15cm（--center-target 调；与预①并行）
  复位 双臂 14 关节同步流 + torso SDK 直控 → pick_pre

设计约束（不影响摇操）：空闲零指令零占用；触发时才 acquire+start 控制器；
完成后 stop+release 归还权限；摇操栈占控制器时 acquire 失败=报错不动作。

键位：回车/空格/r = 触发   q = 退出   Ctrl-C = 退出
用法（flash_pyrt311 环境）：
  python restore_resident.py                     # 常驻
  python restore_resident.py --once              # 触发一次后退出（测试）
  python restore_resident.py --no-pre            # 手上无件：跳过张爪+收拢
  数采循环（12-11 定案）：记录→保存→复位→**摇操侧重新使能**→接着摇。
  （复位后摇操不重新使能=绑定失效无反应；reload 兜底已实验判死勿再试）
数采模式（无 service_motion_plan，12-11 起全功能可用）：
  裸跑=张爪 ∥ 向心收拢（kin_local 本地数值 IK，对拍 PASS）→ 复位，与
  WORKING 模式行为一致，采集全循环不必切 WORKING。
  --open-release 仍保留=跳过收拢只松爪复位（件已放稳时用）。
"""
from __future__ import annotations

import argparse
import select
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pose_lib import load_lib, restore_arms_stream   # noqa: E402
from grip_close import send_width                    # noqa: E402

TORSO_JOINT = "torso_lift_joint1"
ARMS = ("right_arm", "left_arm")
GRIP_CTRLS = ("right_gripper_ctrl", "left_gripper_ctrl")
GRIPS = ("right_gripper", "left_gripper")
# omnilink 2.3.6 就绪门禁要求接管前控制器 running，复位后不再 stop+release
KEEP_CTRL = True


def read_key(timeout=0.4):
    """单键读取（cbreak，Ctrl-C 仍可中断）；非 tty（管道）回退按行读取。"""
    if not sys.stdin.isatty():
        line = sys.stdin.readline()
        return (line.strip().lower() or "\n")
    import termios
    import tty
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        r, _, _ = select.select([sys.stdin], [], [], timeout)
        if r:
            return sys.stdin.read(1)
        return None
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def restore_torso(robot, torso_val):
    """torso SDK 直控（blocking 限速 0.3 m/s）。
    控制器无需 acquire（真机实证 acquire torso_pvt_ctrl=INVALID_INPUT，
    start torso 直接 SUCCESS）。"""
    st_s = robot.start_controller("torso")
    print(f"[torso] start torso → {st_s}", flush=True)
    if not str(st_s).startswith("ControlStatus.SUCCESS"):
        return False
    st = robot.set_joint_positions(
        [float(torso_val)], joint_names=[TORSO_JOINT],
        is_blocking=True, speed_rad_s=0.3, timeout_s=45.0)
    print(f"[torso] → {st}", flush=True)
    ok = str(st).startswith("ControlStatus.SUCCESS")
    if ok:
        cur = robot.get_joint_positions(joint_names=[TORSO_JOINT])
        print(f"[torso] 到位误差 "
              f"{abs(float(cur[0]) - float(torso_val)) * 1000:.1f} mm", flush=True)
    return ok


def release_all(robot):
    if KEEP_CTRL:
        print("[ctrl] keep-running: 跳过 stop/release（2.3.6 门禁要求）", flush=True)
        return
    """复位后归还控制器权限。
    ⚠ release_controller 收组名（"right_arm"）非 ctrl 全名——传 ctrl 全名
    =INVALID_INPUT（12-04 真机实证）。
    ⚠ acquire 在 WBCS 层是系统级切换（与 switch_controller 同一请求），
    释放后摇操侧绑定失效且不会自愈——**正解=摇操侧重新使能即接管**
    （12-11 真机定案）；reload_controller 兜底实验=各组全 FAULT 无效，
    勿再试。数采循环=记录→保存→复位→重新使能→接着摇。"""
    for g in ARMS + ("torso",) + GRIPS:
        try:
            print(f"[ctrl] stop {g} → {robot.stop_controller(g)}", flush=True)
        except Exception:
            pass
    for g in ARMS + ("torso",) + GRIPS:
        try:
            print(f"[ctrl] release {g} → {robot.release_controller(g)}", flush=True)
        except Exception:
            pass


def open_grippers(robot, width, effort=10.0, seconds=2.0):
    """同步张开双爪到 width（爪组 acquire+start，20Hz 重发，回读打印）。"""
    for ctrl in GRIP_CTRLS:
        robot.acquire_controller(ctrl)
        st = robot.start_controller(ctrl.replace("_ctrl", ""))
        print(f"[grip] {ctrl} start → {st}", flush=True)
    nxt = time.perf_counter()
    t0 = nxt
    while time.perf_counter() - t0 < seconds:
        send_width(robot, width, 0.1, effort)
        nxt += 0.05
        slp = nxt - time.perf_counter()
        if slp > 0:
            time.sleep(slp)
        else:
            nxt = time.perf_counter()
    time.sleep(0.3)
    for n in GRIPS:
        w = float(robot.get_gripper_state(n).width)
        print(f"[grip] {n} 回读 {w*1000:.1f} mm（目标 {width*1000:.1f}）", flush=True)


def center_local(robot, center_target):
    """数采模式向心收拢（kin_local 数值 IK，无 motion 服务依赖）。
    与 retract --dir center 同语义：双臂 EE 水平朝装配中点收拢到半距
    center_target，z 与姿态冻结；30Hz 关节流。FK/IK 全走本地孪生 URDF
    （12-11 对拍 PASS：使用域 200/200 逐位一致）。"""
    import numpy as np
    from kin_local import fk, ik_arm, load_limits
    from retract_arms_sync import stream_table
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
    mid = (ee["right_arm"][0] + ee["left_arm"][0]) / 2.0
    span = float(np.linalg.norm(ee["left_arm"][0] - ee["right_arm"][0]))
    dist = max(0.0, span / 2.0 - center_target)
    print(f"[center-local] 爪距 {span*1000:.0f}mm → 目标半距 "
          f"{center_target*1000:.0f}mm（每侧收拢 {dist*1000:.1f}mm）", flush=True)
    if dist <= 0.005:
        print("已在目标内（每侧差 ≤5mm），无需收拢。")
        return 0
    n = max(2, int(dist / 0.08 * 30))
    table, seed = [], {c: cur_q[c].copy() for c in ARMS}
    for i in range(1, n + 1):
        d = dist * i / n
        row = []
        for c in ARMS:
            v = np.array([mid[0] - ee[c][0][0], mid[1] - ee[c][0][1], 0.0])
            ln = float(np.linalg.norm(v))
            if ln < 1e-6:
                print("✗ 已在装配中点，无法向心收拢", file=sys.stderr)
                return 3
            q, info = ik_arm(ee[c][0] + v / ln * d, ee[c][1], seed[c],
                             torso_h, c, lims.get(c))
            if q is None:
                print(f"✗ {c} 收拢 IK 失败@{d*1000:.0f}mm：{info}", file=sys.stderr)
                return 1
            row.append(q)
            seed[c] = q
        table.append(np.concatenate([row[0], row[1]]))
    print(f"规划 {len(table)} 点 @30Hz（{len(table)/30:.1f}s），下发中…")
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
    print("[center-local] 向心收拢完成 ✓")
    return 0


def do_restore(robot, motion, pose, args):
    t0 = time.monotonic()
    th = None
    if not args.no_pre:
        if motion is None:
            if args.open_release:
                # 数采模式：跳过收拢，只松爪脱件（件应已放稳，松爪即脱手）
                print("─ 数采模式：跳过收拢，只松爪脱件（件应已放稳）+ 复位",
                      flush=True)
                open_grippers(robot, args.open_width)
            else:
                # 数采模式（无 service_motion_plan）：向心收拢走 kin_local 本地
                # 数值 IK（12-11 对拍 PASS），行为与 WORKING 模式一致——张爪∥收拢
                print("─ 数采模式：张爪 ∥ 向心收拢（本地运动学 kin_local）",
                      flush=True)
                th = threading.Thread(target=open_grippers,
                                      args=(robot, args.open_width), daemon=True)
                th.start()
                rc = center_local(robot, args.center_target)
                if rc != 0:
                    print(f"✗ 本地向心收拢失败 rc={rc}（不执行复位，保持现状）",
                          file=sys.stderr)
                    release_all(robot)
                    return rc
                th.join(timeout=6.0)
        else:
            # 预①张爪与预②向心收拢并行（爪线程独立组接口，臂收拢走主线程）
            print("─ 预复位：张爪 ∥ 向心收拢（并行）", flush=True)
            th = threading.Thread(target=open_grippers,
                                  args=(robot, args.open_width), daemon=True)
            th.start()
            import retract_arms_sync
            rc = retract_arms_sync.run(robot, motion, move_dir="center",
                                       center_target=args.center_target,
                                       tcp_speed=0.08, yes=True,
                                       lim_margin=args.center_lim_margin,
                                       settle=False)
            th.join(timeout=6.0)
            if rc != 0:
                print(f"✗ 向心收拢失败 rc={rc}（不执行复位，保持现状）", file=sys.stderr)
                release_all(robot)
                return rc
    print("─ 复位：双臂+躯干 → 存档姿态", flush=True)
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
        print(f"复位完成 ✓（{dt:.1f}s），控制器已释放归还\n", flush=True)
        return 0
    print(f"✗ torso 复位未确认（{dt:.1f}s），控制器已释放\n", flush=True)
    return 5


def print_prompt(args):
    print(f"[worker] 按 回车/空格/r 复位 {args.pose}（张爪 "
          f"{args.open_width*1000:.1f}mm → 向心收到半距 "
          f"{args.center_target*1000:.0f}mm → 复位），q 退出", flush=True)


def main():
    ap = argparse.ArgumentParser(description="复位常驻 worker（张爪→向心脱件→复位）")
    ap.add_argument("--pose", default="pick_pre", help="复位目标档位（默认 pick_pre）")
    ap.add_argument("--speed", type=float, default=0.8, help="双臂流关节速度 rad/s（默认 0.8）")
    ap.add_argument("--open-pct", type=float, default=80.0,
                    help="预复位①张爪行程百分比 0-100（默认 80=89.4mm，用户定案）")
    ap.add_argument("--center-target", type=float, default=0.20,
                    help="预复位②收拢目标半距：每爪距装配中点 X m（默认 0.20="
                         "终态爪距 40cm，用户定案）；已在目标内则不动（防碰撞）")
    ap.add_argument("--center-lim-margin", type=float, default=0.05,
                    help="收拢限位预检保护带 rad（默认 0.05；摇操贴边构型 j2/"
                         "j4 离限位 <50mrad 会拒动，可降到 0.02 放行）")
    ap.add_argument("--no-pre", action="store_true",
                    help="跳过张爪+向心收拢（手上无件时）")
    ap.add_argument("--open-release", action="store_true",
                    help="数采模式：跳过向心收拢，只松爪脱件+复位"
                         "（件须已用摇操放稳，松爪即脱手）")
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
    # init 从头包进 try/finally：robot 已 init 后任何失败路径都必须优雅三连
    # （否则进程退出段 Segmentation fault，10-28 教训）
    try:
        if not robot.init(set()):
            print("✗ robot init 失败", file=sys.stderr)
            return 2
        motion = GalbotMotion()               # 预复位②向心收拢的 IK/FK 用
        if not motion.init():
            print("⚠ motion 服务不可用（数采模式会停 service_motion_plan）"
                  "——预复位②向心收拢禁用；双臂+torso 复位不受影响"
                  "（手上无件时加 --no-pre 可用）", file=sys.stderr, flush=True)
            motion = None
        print("[worker] 会话就绪（常驻）", flush=True)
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
        print("\n[worker] 退出", file=sys.stderr)
    finally:
        robot.request_shutdown()
        robot.wait_for_shutdown()
        robot.destroy()
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
