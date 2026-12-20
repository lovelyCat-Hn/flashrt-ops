#!/usr/bin/env python
"""定位锁丢失后的种子扫描重锁：围绕中心撒估计位姿网格，锁上即停。

背景：挪机/抬动后定位锁必断，relocalize 的种子需在真实位姿附近的收敛
盆内；方向/位置记不清时手动猜种子低效，本工具围绕中心自动扫（零运动，
只发 relocalize 估计）。2026-12-14 实测本图 yaw 估计差 154° 也能锁上，
故首选单 yaw 扫位置，第二遍才扩 yaw。

用法（PYTHONPATH=/userdata/update/manual_update/lib，flash_pyrt311）：
  python relocal_sweep.py                          # 默认中心 (0,0) yaw=-154
  python relocal_sweep.py --x -22.9 --y 4.9 --yaw-deg -154
  python relocal_sweep.py --radius 5 --step 1.5 --per-seed 5

退出码: 0 锁上 / 1 全部种子未锁
"""
import argparse
import math
import os
import time


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--x", type=float, default=0.0, help="中心 x m（map 系）")
    ap.add_argument("--y", type=float, default=0.0, help="中心 y m（map 系）")
    ap.add_argument("--yaw-deg", type=float, default=-154.0,
                    help="首选 yaw 种子 deg（默认=本图上次已知朝向）")
    ap.add_argument("--radius", type=float, default=5.0, help="扫描半径 m")
    ap.add_argument("--step", type=float, default=1.5, help="网格步距 m")
    ap.add_argument("--per-seed", type=float, default=5.0, help="每种子等待 s")
    ap.add_argument("--extra-yaws", type=float, nargs="*", default=[-60.0, 60.0, 150.0],
                    help="第二遍追加 yaw 种子（第一遍全败才跑）")
    args = ap.parse_args()

    from galbot_sdk.s1 import GalbotRobot, GalbotNavigation, S1ControllerName
    robot = GalbotRobot()
    if not robot.init(set()):
        print("robot.init 失败")
        os._exit(1)
    time.sleep(0.5)
    st = robot.start_controller("all")
    print("start_controller('all') →", st)
    if not str(st).startswith("ControlStatus.SUCCESS"):
        robot.request_shutdown()
        robot.wait_for_shutdown()
        robot.destroy()
        os._exit(1)
    nav = GalbotNavigation()
    if not nav.init():
        print("nav.init 失败")
        robot.request_shutdown()
        robot.wait_for_shutdown()
        robot.destroy()
        os._exit(1)
    st_sw = robot.switch_controller(S1ControllerName.SWERVE_CHASSIS_POSE_CTRL)
    print("switch_controller(SWERVE_CHASSIS_POSE_CTRL) →", st_sw)

    def pose7(x, y, yaw_deg):
        half = math.radians(yaw_deg) / 2.0
        return [x, y, 0.0, 0.0, 0.0, math.sin(half), math.cos(half)]

    def read_pose():
        try:
            p = nav.get_current_pose()
            yaw = math.degrees(math.atan2(2.0 * (p[6] * p[5] + p[3] * p[4]),
                                          1.0 - 2.0 * (p[4] ** 2 + p[5] ** 2)))
            return float(p[0]), float(p[1]), yaw
        except Exception:
            return None

    def try_seed(x, y, yaw_deg, wait):
        print("  种子 x=%+.2f y=%+.2f yaw=%+.1f° …" % (x, y, yaw_deg), flush=True)
        t0 = time.time()
        while time.time() - t0 < wait:
            try:
                nav.relocalize(pose7(x, y, yaw_deg))
            except Exception:
                pass
            time.sleep(0.5)
            try:
                if nav.is_localized():
                    p = read_pose()
                    print("  ✅ 锁上（%.1fs）  %s" % (
                        time.time() - t0,
                        ("x=%+.3f y=%+.3f yaw=%+.2f°" % p) if p else "位姿未知"))
                    return True
            except Exception:
                pass
        return False

    n = max(1, int(round(args.radius / args.step)))
    offsets = [(0.0, 0.0)]
    for r in range(1, n + 1):
        d = r * args.step
        for dx, dy in ((d, 0), (0, d), (-d, 0), (0, -d),
                       (d, d), (-d, d), (-d, -d), (d, -d)):
            offsets.append((dx, dy))

    seeds = [(args.x + dx, args.y + dy, args.yaw_deg) for dx, dy in offsets]
    for yaw in args.extra_yaws:
        seeds += [(args.x + dx, args.y + dy, yaw) for dx, dy in offsets]

    locked = False
    try:
        total = len(seeds)
        for i, (x, y, yaw) in enumerate(seeds, 1):
            print("[%d/%d]" % (i, total), flush=True)
            if try_seed(x, y, yaw, args.per_seed):
                locked = True
                break
    finally:
        try:
            nav.stop_navigation()
        except Exception:
            pass
        try:
            robot.request_shutdown()
            robot.wait_for_shutdown()
            robot.destroy()
            print("SDK 已关闭")
        except Exception as e:
            print(f"SDK 关闭异常（忽略）：{e}")

    print("[sweep] " + ("定位已恢复" if locked else "全部 %d 个种子未锁——"
          "核对中心/radius 是否覆盖真实位置，或检查地图/栈健康" % len(seeds)))
    os._exit(0 if locked else 1)


if __name__ == "__main__":
    main()
