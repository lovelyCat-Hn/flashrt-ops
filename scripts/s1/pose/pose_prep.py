"""一键姿态准备流（2026-12-01）：把三步工具串联成一条命令，中途零停顿——
  ① align_yaw    第一步·朝向对齐（match：冻水平误差小的爪，另一爪对齐它）
  ② sync_rotate  第二步·持棍转身 θ→90° + 开口轴同步靠齐 y 向水平
  ③ center_arms  对中（两末端中点 y → 0，对齐机器人中线）
姿态全部实时读取现算（通用不写死）；各阶段 --yes 直通，任一阶段规划/
执行失败（rc≠0）立即停链，不带着坏状态继续。restore step2_start 不含在
内——需要可重复起点时先手动复位再跑本工具。

用法（PYTHONPATH=/data/galbot/lib flash_pyrt311）：
  python pose_prep.py --dry-run      # 三阶段依次干跑（零运动，看各段方案）
  python pose_prep.py                # 一次确认后全链自动执行
  python pose_prep.py --skip-center  # 只跑 ①②（不做对中）
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STAGES = [
    ("第一步·朝向对齐", "align_yaw.py"),
    ("第二步·转身+开口轴靠齐", "sync_rotate.py"),
    ("对中", "center_arms.py"),
]


def main():
    ap = argparse.ArgumentParser(description="一键姿态准备流（对齐→转身靠齐→对中）")
    ap.add_argument("--dry-run", action="store_true", help="三阶段依次干跑（零运动）")
    ap.add_argument("--yes", action="store_true", help="跳过开链确认")
    ap.add_argument("--skip-center", action="store_true", help="只跑 ①②，不对中")
    args = ap.parse_args()

    stages = STAGES[:2] if args.skip_center else STAGES
    if not args.yes and not args.dry_run:
        input(f"⚠ 全链 {len(stages)} 阶段自动执行、中途不再确认。"
              "确认无遮挡、急停可及后回车…")

    for title, script in stages:
        print(f"\n{'=' * 52}\n== {title}（{script}）\n{'=' * 52}", flush=True)
        cmd = [sys.executable, str(HERE / script)]
        cmd += ["--dry-run"] if args.dry_run else ["--yes"]
        rc = subprocess.call(cmd)
        if rc != 0:
            print(f"\n✗ 阶段失败（rc={rc}）：{title}，停链不继续", file=sys.stderr)
            return rc
        print(f"── {title} 完成 ✓", flush=True)

    print(f"\n全链 {len(stages)} 阶段完成 ✓")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
