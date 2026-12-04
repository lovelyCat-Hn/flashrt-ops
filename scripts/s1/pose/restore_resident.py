"""复位常驻 worker（2026-12-04）：SDK 会话常驻，按键触发 pick_pre 复位。

数采人员摇操结束后免冷启动一键复位。设计约束（不影响摇操）：
  · 空闲时不发任何指令、不占任何控制器——只是一个挂着的 SDK 客户端；
  · 触发时才 acquire+start 臂/torso 控制器；
  · 复位完成后立即 stop+release 归还权限（摇操方可直接接管）；
  · 摇操栈仍占控制器时 acquire 会失败→报错不动作（不抢）。

每次复位（~3.5s）：
  ① 双臂 14 关节同步流 → 存档双臂值（复用 pose_lib.restore_arms_stream）
  ② torso SDK 直控 → 存档躯干高度（s1_warm 同款 blocking 限速 0.2 m/s）

键位：回车/空格/r = 复位   q = 退出   Ctrl-C = 退出
用法（flash_pyrt311 环境）：
  python restore_resident.py                     # 常驻，默认 pick_pre
  python restore_resident.py --pose pick_pre --once   # 单次复位后退出
  python restore_resident.py --speed 0.3         # 臂复位提速
"""
from __future__ import annotations

import argparse
import select
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pose_lib import load_lib, restore_arms_stream   # noqa: E402

TORSO_JOINT = "torso_lift_joint1"
ARMS = ("right_arm", "left_arm")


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
    """torso SDK 直控（s1_warm 同款 blocking 限速 0.2 m/s）。"""
    st_a = robot.acquire_controller("torso_pvt_ctrl")
    print(f"[torso] acquire torso_pvt_ctrl → {st_a}", flush=True)
    st_s = robot.start_controller("torso")
    print(f"[torso] start torso → {st_s}", flush=True)
    if not str(st_s).startswith("ControlStatus.SUCCESS"):
        return False
    st = robot.set_joint_positions(
        [float(torso_val)], joint_names=[TORSO_JOINT],
        is_blocking=True, speed_rad_s=0.2, timeout_s=45.0)
    print(f"[torso] → {st}", flush=True)
    ok = str(st).startswith("ControlStatus.SUCCESS")
    if ok:
        cur = robot.get_joint_positions(joint_names=[TORSO_JOINT])
        print(f"[torso] 到位误差 "
              f"{abs(float(cur[0]) - float(torso_val)) * 1000:.1f} mm", flush=True)
    return ok


def release_all(robot):
    """复位后归还控制器权限（摇操方可直接接管）。"""
    for g in ARMS + ("torso",):
        try:
            print(f"[ctrl] stop {g} → {robot.stop_controller(g)}", flush=True)
        except Exception:
            pass
    for c in tuple(f"{g}_pvt_ctrl" for g in ARMS) + ("torso_pvt_ctrl",):
        try:
            print(f"[ctrl] release {c} → {robot.release_controller(c)}", flush=True)
        except Exception:
            pass


def do_restore(robot, pose, speed):
    t0 = time.monotonic()
    print("⚠ 复位将把双臂+躯干移到存档姿态——确认摇操已结束、手上无件", flush=True)
    rc = restore_arms_stream(pose, list(ARMS), speed=speed, yes=True, robot=robot)
    if rc != 0:
        print(f"✗ 双臂复位失败 rc={rc}", file=sys.stderr)
        return rc
    ok = restore_torso(robot, pose["torso"][0])
    release_all(robot)
    dt = time.monotonic() - t0
    if ok:
        print(f"复位完成 ✓（{dt:.1f}s），控制器已释放归还\n", flush=True)
        return 0
    print(f"✗ torso 复位未确认（{dt:.1f}s），控制器已释放\n", flush=True)
    return 5


def main():
    ap = argparse.ArgumentParser(description="复位常驻 worker（按键触发 pick_pre 复位）")
    ap.add_argument("--pose", default="pick_pre", help="复位目标档位（默认 pick_pre）")
    ap.add_argument("--speed", type=float, default=0.5, help="双臂流关节速度 rad/s（默认 0.5）")
    ap.add_argument("--once", action="store_true", help="复位一次后退出（测试用）")
    args = ap.parse_args()

    lib = load_lib()
    if args.pose not in lib["poses"]:
        print(f"✗ poses.yaml 缺档位 {args.pose}", file=sys.stderr)
        return 6
    pose = lib["poses"][args.pose]
    if "torso" not in pose:
        print(f"✗ 档位 {args.pose} 缺 torso 段（本 worker 固定双臂+躯干）",
              file=sys.stderr)
        return 6

    from galbot_sdk.s1 import GalbotRobot
    robot = GalbotRobot()
    if not robot.init(set()):
        print("✗ robot init 失败", file=sys.stderr)
        return 2
    print(f"[worker] 会话就绪（常驻）：按 回车/空格/r 复位 {args.pose}，q 退出",
          flush=True)
    rc = 0
    try:
        if args.once:
            rc = do_restore(robot, pose, args.speed)
        else:
            while True:
                k = read_key()
                if k is None:
                    continue
                if k in ("q", "Q", "\x03"):
                    break
                if k in ("\n", "\r", " ", "r", "R"):
                    rc = do_restore(robot, pose, args.speed)
    except KeyboardInterrupt:
        print("\n[worker] 退出", file=sys.stderr)
    finally:
        robot.request_shutdown()
        robot.wait_for_shutdown()
        robot.destroy()
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
