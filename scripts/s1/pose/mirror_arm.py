"""S1 双臂镜像：指定源臂，另一臂按零位对称（逐关节取负）跟过来。

语义与 yuqiz pose.json 的对称姿态同款：left_arm_jointN = −right_arm_jointN
（左右限位区间互为相反数，取负后天然落在对侧限位内，仍过 URDF 限位闸）。
只动臂 7 关节，torso/head/爪不参与。下发走官方 keyframe 接口
set_joint_positions（blocking，默认 0.2 rad/s 慢速），到位后按容差复验。

⚠ 会真实运动机械臂——急停可及后再确认。

用法：
  PYTHONPATH=/data/galbot/lib ~/miniforge3/envs/flash_pyrt311/bin/python mirror_arm.py --arm right
      # 右臂为源，左臂镜像到 −右臂值
  ... --arm left --dry-run          # 只打印源读数与目标，不运动
  ... --yes                         # 跳过回车确认（编排用，自担责任）
  ... --speed 0.1 --tol 0.02        # 慢速/收紧容差
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from xml.etree import ElementTree

try:
    from galbot_sdk.s1 import ControlStatus, GalbotRobot
except ImportError:
    raise SystemExit("缺 galbot_sdk：PYTHONPATH=/data/galbot/lib 再跑")

MODEL = Path("/data/galbot/config/galbot_description/galbot_s1_description/galbot_s1_cali.urdf")
ARMS = {
    "left": (f"left_arm_joint{i}" for i in range(1, 8)),
    "right": (f"right_arm_joint{i}" for i in range(1, 8)),
}
ARMS = {k: tuple(v) for k, v in ARMS.items()}
VERIFY_WINDOW_S = 2.0
MOVE_TIMEOUT_S = 45.0


def load_limits():
    limits = {}
    for j in ElementTree.parse(MODEL).findall("joint"):
        lim = j.find("limit")
        if lim is not None and "lower" in lim.attrib and "upper" in lim.attrib:
            limits[j.attrib["name"]] = (float(lim.attrib["lower"]), float(lim.attrib["upper"]))
    return limits


def read_arm(robot, names):
    vals = robot.get_joint_positions(joint_names=list(names))
    if len(vals) != len(names) or not all(math.isfinite(v) for v in vals):
        raise RuntimeError(f"{names[0].split('_')[0]} 臂读数无效")
    return list(vals)


def verify(robot, names, targets, tol):
    deadline = time.monotonic() + VERIFY_WINDOW_S
    errs = None
    while True:
        vals = read_arm(robot, names)
        errs = [abs(a - b) for a, b in zip(vals, targets)]
        if max(errs) <= tol:
            return max(errs)
        if time.monotonic() >= deadline:
            return max(errs)
        time.sleep(0.1)


def main():
    ap = argparse.ArgumentParser(description="S1 双臂镜像（源臂取负写到对侧臂）")
    ap.add_argument("--arm", required=True, choices=["left", "right"],
                    help="源臂：--arm right=左臂镜像右臂；--arm left=右臂镜像左臂")
    ap.add_argument("--dry-run", action="store_true", help="只打印源读数与镜像目标，不运动")
    ap.add_argument("--yes", "-y", action="store_true", help="跳过回车确认")
    ap.add_argument("--speed", type=float, default=0.2, help="关节速度 rad/s（默认 0.2）")
    ap.add_argument("--tol", type=float, default=0.03, help="到位容差 rad（默认 0.03）")
    args = ap.parse_args()

    src_side, dst_side = args.arm, "left" if args.arm == "right" else "right"
    src_names, dst_names = ARMS[src_side], ARMS[dst_side]

    limits = load_limits()

    robot = GalbotRobot()
    try:
        if not robot.init(set()):
            raise RuntimeError("SDK init 失败，请检查机器人服务")
        try:
            src = read_arm(robot, src_names)
            targets = [-v for v in src]
            for name, v in zip(dst_names, targets):
                if name not in limits:
                    raise RuntimeError(f"URDF 缺 {name} 的限位，拒发")
                lo, hi = limits[name]
                if not lo <= v <= hi:
                    raise RuntimeError(f"镜像目标超限：{name} 目标 {v:+.4f} ∉ [{lo}, {hi}]")

            print(f"源臂 = {src_side}（逐关节取负 → {dst_side}）")
            for sn, dn, s, t in zip(src_names, dst_names, src, targets):
                print(f"  {sn} {s:+.4f}  →  {dn} {t:+.4f}")

            if args.dry_run:
                print("dry-run：不运动。")
                return 0
            if not args.yes:
                input(f"\n⚠ 即将运动 {dst_side} 臂（{args.speed} rad/s 慢速）。"
                      "确认急停可及后回车开始，Ctrl-C 取消…")

            already = verify(robot, dst_names, targets, args.tol)
            if already <= args.tol:
                print(f"{dst_side} 臂已在容差内（max err {already*1000:.1f} mrad），无需运动。")
                return 0

            status = robot.set_joint_positions(
                targets, [], list(dst_names), True, args.speed, MOVE_TIMEOUT_S)
            if status != ControlStatus.SUCCESS:
                hint = ""
                if status == ControlStatus.FAULT:
                    hint = "（若双臂 DISABLED 锁存：wbcs_test soft_resumec 或等故障自清，见 probe_ctrl_state.py）"
                raise RuntimeError(f"运动失败：SDK 状态 {status}{hint}")

            err = verify(robot, dst_names, targets, args.tol)
            if err > args.tol:
                raise RuntimeError(f"未通过到位校验：max err {err*1000:.1f} mrad > {args.tol*1000:.0f} mrad")
            print(f"镜像完成，到位校验通过（max err {err*1000:.1f} mrad）。")
            return 0
        finally:
            robot.request_shutdown()
            robot.wait_for_shutdown()
            robot.destroy()
    except KeyboardInterrupt:
        print("\n已中断。", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"镜像失败：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
