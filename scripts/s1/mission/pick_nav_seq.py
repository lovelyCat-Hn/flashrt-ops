"""pick 位三步序列（2026-12-03 单会话版）：收臂 → 导航 pick_1 → 抓取姿态。

  ① restore pose_1203b   双臂收拢（行车姿态）+ 躯干降至 0.342（12-20 补）
  ② go pick_1            底盘导航（pns_point.do_go：地图一致性闸+可达闸+到位判据）
  ③ restore pick_pre     双臂复位到预抓取姿态（含躯干高度 0.342）

实现：**单 SDK 会话进程内串联**（官方 pyi：destroy 后同进程不可重 init=
一生一会话）——12-03 用户反馈子进程版步间间隔长，重写。导航会话复用
pns_point 模块级 robot/nav 种子（11-12 常驻化遗产，冷启动 ~8s 只付一次），
bring_up 只做每步必做的控制器切换+定位确认；默认速度 0.25（规划层硬顶
0.3，可 --speed 0.3 拉满）。任一步 rc≠0 立即停链。

⚠ --dry-run 语义：臂两步只规划不下发；导航步做地图闸/可达性查询但不
下发运动——但 bring_up 会真实切换底盘控制器（与 pns_point CLI --dry-run
行为一致），属控制态变化非运动。

用法（flash_pyrt311 环境）：
  python pick_nav_seq.py --dry-run    # 规划+可达性查询，不下发运动
  python pick_nav_seq.py              # 一次确认后自动执行
  python pick_nav_seq.py --yes        # 跳过确认
  python pick_nav_seq.py --label dock --speed 0.3   # 换目标点/拉满速度
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "pose"))
sys.path.insert(0, str(_ROOT / "nav"))

import pns_point                       # noqa: E402  尾部 __main__ 护栏，import 无副作用
import pose_lib                        # noqa: E402
from pose_lib import load_lib, restore_arms_stream   # noqa: E402

POSE_TUCKED = "pose_1203b"
POSE_GRASP = "pick_pre"
NAV_RC = {0: "成功", 2: "初始化或定位失败", 3: "不可达未下发", 4: "未到位",
          5: "控制器切换失败", 6: "标签不存在", 7: "点位文件损坏", 8: "地图不一致"}
ARM_SPEED = 0.5                        # 臂关节流速度 rad/s（与 restore 默认一致）


def restore_torso(robot, pose, title, dry_run):
    """档位含 torso 时补躯干复位（12-20：臂值按档位躯干高度标定，躯干不
    对上则末端整体偏移——场景2 链常把躯干留在 0.73 顶格）。用 stream_torso
    平滑梯形（SDK 单发阻塞起步冲）。返回 rc。"""
    torso = pose.get("torso")
    if not torso:
        return 0
    target = float(torso[0])
    if dry_run:
        print(f"[{title}] dry-run：躯干 → {target:.3f} m（零运动）")
        return 0
    return pose_lib.stream_torso(robot, target)


def main():
    ap = argparse.ArgumentParser(description="收臂→导航 pick_1→复位抓取姿态（单 SDK 会话）")
    ap.add_argument("--label", default="pick_1", help="导航目标点位标签（默认 pick_1）")
    ap.add_argument("--speed", type=float, default=0.25,
                    help="导航速度上限 m/s（默认 0.25，规划层硬顶 0.3）")
    ap.add_argument("--dry-run", action="store_true",
                    help="臂只规划；导航只做闸门/可达性查询不下发（控制器切换照做）")
    ap.add_argument("--no-col", action="store_true",
                    help="关导航执行碰撞检查（pick_1 贴墙点：墙距 < 底盘模型半径，"
                         "开着检查必在 ~0.3m 残差被拦『未到位』）")
    ap.add_argument("--yes", action="store_true", help="跳过开链确认")
    args = ap.parse_args()

    lib = load_lib()
    for name in (POSE_TUCKED, POSE_GRASP):
        if name not in lib["poses"]:
            print(f"✗ poses.yaml 缺档位 {name}", file=sys.stderr)
            return 6

    print("序列共 3 步（单 SDK 会话，零子进程）：")
    print(f"  ① restore {POSE_TUCKED}   双臂收拢")
    print(f"  ② go {args.label} --speed {args.speed}   底盘导航"
          + ("（无碰撞检查）" if args.no_col else ""))
    print(f"  ③ restore {POSE_GRASP}   抓取姿态")
    if args.dry_run:
        print("\n[dry-run] 臂只规划、导航只查闸门不下发（底盘控制器切换照做）")
    elif not args.yes:
        input("⚠ 全链含底盘导航运动。确认定位正常、路径无遮挡、急停可及后回车…")

    from galbot_sdk.s1 import GalbotNavigation, GalbotRobot
    robot = GalbotRobot()
    if not robot.init(set()):
        print("✗ robot init 失败", file=sys.stderr)
        return 2
    nav = GalbotNavigation()
    if not nav.init():
        print("✗ nav init 失败", file=sys.stderr)
        return 2
    time.sleep(1.5)
    pns_point.robot = robot               # 会话复用种子：bring_up 跳过自建
    pns_point.nav = nav

    t_all = time.monotonic()
    try:
        # ① 收臂（双臂 + 躯干降到行车高度）
        print(f"\n{'=' * 52}\n== 步骤 1/3·收臂（{POSE_TUCKED}）\n{'=' * 52}", flush=True)
        rc = restore_arms_stream(lib["poses"][POSE_TUCKED],
                                 ["right_arm", "left_arm"],
                                 speed=ARM_SPEED, dry_run=args.dry_run,
                                 yes=True, robot=robot)
        if rc == 0:
            rc = restore_torso(robot, lib["poses"][POSE_TUCKED], "收臂",
                               args.dry_run)
        print(f"── 步骤 1 rc={rc}" + (" ✓" if rc == 0 else " ✗ 停链"), flush=True)
        if rc != 0:
            return rc
        time.sleep(0.3)

        # ② 导航
        print(f"\n{'=' * 52}\n== 步骤 2/3·导航 {args.label}\n{'=' * 52}", flush=True)
        opts = {"file": pns_point.DEFAULT_FILE, "note": "", "force": False,
                "ignore_map": False, "dry": args.dry_run, "speed": args.speed,
                "timeout": 120.0, "omni": False, "no_col": args.no_col,
                "relocal": None}
        t0 = time.monotonic()
        rc = pns_point.do_go(opts, args.label)
        try:
            nav.stop_navigation()
        except Exception:
            pass
        dt = time.monotonic() - t0
        print(f"── 步骤 2 rc={rc}（{dt:.1f}s）· {NAV_RC.get(rc, '')}"
              + (" ✓" if rc == 0 else " ✗ 停链"), flush=True)
        if rc != 0:
            return rc
        time.sleep(0.3)

        # ③ 抓取姿态（双臂 + 躯干对齐档位高度）
        print(f"\n{'=' * 52}\n== 步骤 3/3·抓取姿态（{POSE_GRASP}）\n{'=' * 52}", flush=True)
        rc = restore_arms_stream(lib["poses"][POSE_GRASP],
                                 ["right_arm", "left_arm"],
                                 speed=ARM_SPEED, dry_run=args.dry_run,
                                 yes=True, robot=robot)
        if rc == 0:
            rc = restore_torso(robot, lib["poses"][POSE_GRASP], "抓取姿态",
                               args.dry_run)
        print(f"── 步骤 3 rc={rc}" + (" ✓" if rc == 0 else " ✗ 停链"), flush=True)
        if rc != 0:
            return rc

        print(f"\n全链 3 步完成 ✓（总耗时 {time.monotonic() - t_all:.1f}s）")
        return 0
    except KeyboardInterrupt:
        print("\n被中断（当前步骤停止，臂留在原位）", file=sys.stderr)
        return 130
    finally:
        try:
            if pns_point.nav is not None:
                pns_point.nav.stop_navigation()
        except Exception:
            pass
        robot.request_shutdown()
        robot.wait_for_shutdown()
        robot.destroy()


if __name__ == "__main__":
    raise SystemExit(main())
