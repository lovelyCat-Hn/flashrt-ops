"""pick 位三步序列（2026-12-03）：收臂 → 导航到 pick_1 → 复位抓取姿态。

  ① pose_lib.py  restore pose_1203b        双臂收拢（行车姿态，restore 只动双臂）
  ② nav_point.py go pick_1 --speed 0.15    底盘导航到 pick 点位（map 系绝对目标）
  ③ pose_lib.py  restore pose_1203         双臂复位到抓取姿态

实现：全子进程串联——nav_point 退出走 os._exit（S1 segfault 教训）不可
import；pose_lib 每步独立 SDK 会话，互不污染。任一步 rc≠0 立即停链。

前提：定位服务在跑（score≥0.8）、pick_1 点位与当前地图一致（nav 自带
地图一致性闸，换图后旧点位会被拒绝）。点位录别的标签可用 --label 换。

用法（flash_pyrt311 环境）：
  python pick_nav_seq.py --dry-run    # 只打印将执行的命令，零执行
  python pick_nav_seq.py              # 一次确认后自动执行
  python pick_nav_seq.py --yes        # 跳过确认
  python pick_nav_seq.py --label dock --speed 0.1   # 换目标点/降速
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

POSE_DIR = Path(__file__).resolve().parent.parent / "pose"

# (标题, argv, 子进程超时 s)
STEPS = [
    ("收臂（行车姿态）",
     ["pose_lib.py", "restore", "POSE_TUCKED", "--yes"], 120),
    ("导航到 pick 点位",
     ["nav_point.py", "go", "NAV_LABEL", "--speed", "NAV_SPEED"], 240),
    ("复位抓取姿态",
     ["pose_lib.py", "restore", "POSE_GRASP", "--yes"], 120),
]
POSE_TUCKED = "pose_1203b"
POSE_GRASP = "pose_1203"
NAV_RC = {0: "成功", 2: "初始化或定位失败", 3: "不可达未下发", 4: "未到位",
          5: "控制器切换失败", 6: "标签不存在", 7: "点位文件损坏", 8: "地图不一致"}


def main():
    ap = argparse.ArgumentParser(description="收臂→导航 pick_1→复位抓取姿态（三步子进程串联）")
    ap.add_argument("--label", default="pick_1", help="导航目标点位标签（默认 pick_1）")
    ap.add_argument("--speed", type=float, default=0.15, help="导航速度上限 m/s（默认 0.15）")
    ap.add_argument("--dry-run", action="store_true", help="只打印将执行的命令")
    ap.add_argument("--yes", action="store_true", help="跳过开链确认")
    args = ap.parse_args()

    fills = {"POSE_TUCKED": POSE_TUCKED,
             "POSE_GRASP": POSE_GRASP,
             "NAV_LABEL": args.label,
             "NAV_SPEED": str(args.speed)}
    cmds = [[sys.executable] + [fills.get(tok, tok) for tok in argv] for _, argv, _ in STEPS]

    print("序列共 3 步：")
    for (title, _, _), cmd in zip(STEPS, cmds):
        print(f"  · {title}")
    print(f"  目录：{POSE_DIR}")
    if args.dry_run:
        print("\n[dry-run] 将执行：")
        for _, cmd in zip(STEPS, cmds):
            print("  " + " ".join(cmd))
        return 0
    if not args.yes:
        input("⚠ 全链含底盘导航运动。确认定位正常、路径无遮挡、急停可及后回车…")

    for i, ((title, _, timeout), cmd) in enumerate(zip(STEPS, cmds), 1):
        print(f"\n{'=' * 52}\n== 步骤 {i}/3·{title}\n{'=' * 52}\n$ {' '.join(cmd)}", flush=True)
        t0 = time.monotonic()
        try:
            p = subprocess.run(cmd, cwd=str(POSE_DIR), timeout=timeout)
        except subprocess.TimeoutExpired:
            print(f"✗ 步骤 {i} 超时（>{timeout}s），停链", file=sys.stderr)
            return 9
        except KeyboardInterrupt:
            print(f"\n步骤 {i} 被中断", file=sys.stderr)
            return 130
        dt = time.monotonic() - t0
        tag = NAV_RC.get(p.returncode, "") if i == 2 else ""
        print(f"── 步骤 {i} rc={p.returncode}（{dt:.1f}s）{('·' + tag) if tag else ''}"
              + (" ✓" if p.returncode == 0 else " ✗ 停链"), flush=True)
        if p.returncode != 0:
            return p.returncode
        time.sleep(0.5)

    print("\n全链 3 步完成 ✓")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
