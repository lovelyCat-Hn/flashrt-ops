"""第6步·转身-平移组合序列（2026-12-02 固化版）：pose_prep 链尾状态为起点，
按既定小步序列把件调整到目标位姿——三次顺时针转身（绕左端门轴）与
旋转系后退/横移交替。用户真机分 7 步手动验证过（亚毫米复算吻合），
本脚本是同一序列的单会话串联版；验证通过后再整体接进 pose_prep。

⚠ 起点约束：必须从 pose_prep 链尾（⑤ 后的停泊位）起跑——序列是相对
运动，中途状态起跑会叠加在已有转角/位移上。

步骤表（改序列只动这里）：
  turn  = sync_turn（绕左臂夹持点刚体转身，angle 正=俯视逆时针/负=顺时针）
  back  = retract 默认模式（沿两臂朝向均值反向后退=组件自己的"后方"）
  lat   = retract --dir right --own-frame（组件自己的"右"横移）

用法（flash_pyrt311 环境）：
  python turn_shift_seq.py --dry-run     # 全部步骤只规划（零运动）
  python turn_shift_seq.py               # 一次确认后全链自动执行
  python turn_shift_seq.py --reverse     # 自动取逆倒序，逐步复原
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

try:
    import galbot_sdk.s1 as gm
    from galbot_sdk.s1 import GalbotMotion, GalbotRobot
    import sync_turn
    import retract_arms_sync
    from align_level import read_ee
    from align_yaw import quat_to_R
except ImportError as e:
    raise SystemExit(f"依赖缺失（galbot_sdk 或同目录工具）：{e}")

# （种类, 参数）——与用户 12-02 真机手动七连完全一致
STEPS = [
    ("turn", dict(angle=-15.0)),                    # 1. 顺时针 15°（绕左端门轴）
    ("back", dict(distance=0.02, tcp_speed=0.03)),  # 2. 组件后方退 2cm
    ("turn", dict(angle=-5.0)),                     # 3. 顺时针 5°
    ("lat",  dict(distance=0.06, tcp_speed=0.02)),  # 4. 组件右横移 6cm
    ("turn", dict(angle=-5.0)),                     # 5. 顺时针 5°
    ("back", dict(distance=0.02, tcp_speed=0.03)),  # 6. 组件后方退 2cm
    # 7. 右横移 10cm —— 12-02 用户要求暂不启用（需要时取消下行注释）
    # ("lat",  dict(distance=0.10, tcp_speed=0.02)),
]
CHAINS = ("right_arm", "left_arm")
STEP_TAG = {"turn": "转身", "back": "后退", "fwd": "前进",
            "lat": "右横移", "latL": "左横移"}


def reverse_steps(steps):
    """正向序列 → 逆序逆向序列：turn 取反、back↔fwd、右移↔左移。
    每步现读现算，逆向逐步展开后回到正向起点（θ=90° 标准平面）。"""
    inv = []
    for kind, kw in reversed(steps):
        if kind == "turn":
            k2 = dict(kw)
            k2["angle"] = -kw["angle"]
            inv.append(("turn", k2))
        elif kind == "back":
            inv.append(("fwd", dict(kw)))
        elif kind == "lat":
            inv.append(("latL", dict(kw)))
        else:
            raise ValueError(f"未知步骤种类 {kind}")
    return inv


def line_summary(motion):
    """链尾快照：夹持点连线 θ / 间距 / 中点（TCP 基准）。"""
    tcp = {"right_arm": [0.0, 0.0, 0.0], "left_arm": [0.0, 0.0, 0.0]}
    try:
        import yaml
        t = yaml.safe_load((Path(__file__).resolve().parent / "poses.yaml")
                           .read_text(encoding="utf-8")).get("tcp_offset") or {}
        for c in CHAINS:
            if c in t:
                tcp[c] = [float(v) for v in list(t[c])[:3]]
    except Exception:
        pass
    C = {}
    for c in CHAINS:
        ee = read_ee(motion, c)
        q = ee[3:7] / np.linalg.norm(ee[3:7])
        C[c] = ee[0:3] + quat_to_R(q) @ np.array(tcp[c], dtype=float)
    d = C["left_arm"] - C["right_arm"]
    theta = math.degrees(math.atan2(float(d[1]), float(d[0])))
    mid = (C["left_arm"] + C["right_arm"]) / 2
    print(f"链尾快照：连线 θ={theta:+.2f}°  夹持点距 {np.linalg.norm(d)*1000:.1f}mm  "
          f"中点 [{mid[0]:+.4f}, {mid[1]:+.4f}, {mid[2]:+.4f}]")


def run_seq(robot, motion, *, steps=None, grip=None, yes=False, dry_run=False):
    """单 SDK 会话串联 steps（正向或 reverse_steps 的逆向）；任一步 rc≠0 立即停链。
    调用方管理 init/shutdown。"""
    steps = STEPS if steps is None else steps
    total = len(steps)
    print(f"序列共 {total} 步：")
    for i, (kind, kw) in enumerate(steps, 1):
        extra = ""
        if kind == "turn":
            extra = f"{kw['angle']:+.1f}°"
        elif grip is not None:
            extra = f"{kw['distance']*1000:.0f}mm"
        print(f"  {i}. {STEP_TAG[kind]} {extra}")
    if grip is not None:
        print(f"挤压通道：全程 {grip[0]*1000:.1f}mm / effort {grip[2]:.0f}"
              + ("（dry-run 不下发）" if dry_run else ""))
    if not yes and not dry_run:
        start_hint = ("起点必须为正向序列终点（转角+平移完成态）" if steps is not STEPS
                      else "起点必须为 pose_prep 链尾")
        input(f"⚠ {start_hint}。确认后回车开始全链…")

    if not dry_run:
        for c in CHAINS:                      # 幂等：先确保臂控制器就绪
            robot.acquire_controller(f"{c}_pvt_ctrl")
            st = robot.start_controller(c)
            print(f"[ctrl] {c}: start={st}")
            if st != gm.ControlStatus.SUCCESS:
                print(f"✗ {c} start 失败，中止", file=sys.stderr)
                return 6

    for i, (kind, kw) in enumerate(steps, 1):
        print(f"\n{'─' * 52}\n─ 步骤 {i}/{total}·{STEP_TAG[kind]}\n{'─' * 52}", flush=True)
        if kind == "turn":
            rc = sync_turn.run(robot, motion, grip=grip, pivot="left",
                               yes=True, dry_run=dry_run, **kw)
        elif kind == "back":
            rc = retract_arms_sync.run(robot, motion, grip=grip,
                                       yes=True, dry_run=dry_run, **kw)
        elif kind == "fwd":
            rc = retract_arms_sync.run(robot, motion, move_dir="forward",
                                       own_frame=True, grip=grip,
                                       yes=True, dry_run=dry_run, **kw)
        elif kind == "lat":
            rc = retract_arms_sync.run(robot, motion, move_dir="right",
                                       own_frame=True, grip=grip,
                                       yes=True, dry_run=dry_run, **kw)
        else:                                 # latL：组件自己的左
            rc = retract_arms_sync.run(robot, motion, move_dir="left",
                                       own_frame=True, grip=grip,
                                       yes=True, dry_run=dry_run, **kw)
        if rc != 0:
            print(f"\n✗ 步骤 {i} 失败（rc={rc}），停链不继续", file=sys.stderr)
            return rc
        print(f"─ 步骤 {i} 完成 ✓", flush=True)
        if not dry_run:
            time.sleep(0.3)                   # 步间缓冲，末点走稳

    print(f"\n全链 {total} 步完成 ✓")
    if not dry_run:
        line_summary(motion)
    return 0


def main():
    ap = argparse.ArgumentParser(description="第6步序列：三次转身+后退/横移交替（单会话；--reverse 逐步复原）")
    ap.add_argument("--reverse", action="store_true",
                    help="反向复原：自动从 STEPS 取逆倒序（转身取反/后退↔前进/右移↔左移）")
    ap.add_argument("--dry-run", action="store_true", help="全部只规划，不运动")
    ap.add_argument("--yes", action="store_true", help="跳过回车确认")
    ap.add_argument("--grip-pct", type=float, default=1.0,
                    help="全程双爪挤压行程百分比 0-100（默认 1；给 100=保持全开）")
    ap.add_argument("--grip-width", type=float, default=None, help="同 --grip-pct 但绝对宽度 m")
    ap.add_argument("--grip-speed", type=float, default=0.15, help="爪速度帽 m/s")
    ap.add_argument("--grip-effort", type=float, default=100.0,
                    help="爪夹持力上限 N·m（默认 100=用户验证配方；上限 100）")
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
            print("✗ robot init 失败"); return 2
        if not motion.init():
            print("✗ motion init 失败（service_motion_plan 没跑？）"); return 2
        time.sleep(1)
        steps = reverse_steps(STEPS) if args.reverse else STEPS
        return run_seq(robot, motion, steps=steps, grip=grip,
                       yes=args.yes, dry_run=args.dry_run)
    finally:
        robot.request_shutdown()
        robot.wait_for_shutdown()
        robot.destroy()


if __name__ == "__main__":
    raise SystemExit(main())
