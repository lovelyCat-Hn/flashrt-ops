"""场景2 · pick 任务流程编排（随编排推进更新；✔=已实现脚本，□=待编排）。

  pick_step1  对齐+靠齐     ✔（pose_prep ①② 组合）
  pick_step2  拔销拉拔      ✔（默认 50mm，grip-mount 法线修正）
  pick_step3  双爪滚转贴平  ✔（脱销后自由空间做，12-10 真机验证残差 0.1-0.3°）
  pick_step4  平移回 middle ✔ 本脚本（底盘纯平移，朝向保持不变零转向）
  pick_step5  立件旋转等    □（sync_stand --pivot-offset 0.15 待编排）

本文件 = pick_step4_return_middle.py：拔销脱件后，整机**平移**回 middle
点位——带件移动不能带任何转向（件横在双爪上，车头一转件就扫）。
实现：读 s1_nav_points.json 的 middle (x,y) → 调 pns_move_relative.py
`--pos X Y`（绝对目标；该模式缺省终点朝向=当前朝向，零转向是构造保证）
→ 底盘平移由规划器执行，双臂/躯干全程不动，件随机身刚性平移。

⚠ 本步骤 Mostly 倒车+横移（雷达对车尾盲区），默认开 --omni 提高全向
规划优先级——仅当场地方向静态无障碍时使用；带件后整机惯量大，速度
默认 0.15 m/s（pns 硬顶 0.3）。

用法（flash_pyrt311 环境）：
  python pick_step4_return_middle.py --dry-run    # 只查可达性
  python pick_step4_return_middle.py --yes
  python pick_step4_return_middle.py --speed 0.1  # 更稳
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

if True:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    NAV = Path("/home/galbot/holy/scripts/s1/nav")
    POINTS = Path("/home/galbot/holy/data/s1_nav_points.json")


def main():
    ap = argparse.ArgumentParser(description="场景2步骤4：整机平移回 middle（零转向）")
    ap.add_argument("--speed", type=float, default=0.15,
                    help="平移速度上限 m/s（默认 0.15；pns 硬顶 0.3）")
    ap.add_argument("--no-omni", action="store_true",
                    help="不开全向规划优先级（默认开：本步含横移分量）")
    ap.add_argument("--dry-run", action="store_true", help="只查可达性，不下发")
    ap.add_argument("--yes", action="store_true", help="跳过回车确认")
    args = ap.parse_args()

    db = json.loads(POINTS.read_text(encoding="utf-8"))
    mid = db["points"].get("middle")
    if mid is None:
        print("✗ 点位文件缺 middle", file=sys.stderr)
        return 6
    print(f"目标 middle（只用位置，忽略其 yaw）：x={mid['x']:+.3f} y={mid['y']:+.3f}")
    print("语义：底盘纯平移至该点，朝向保持当前值不变（pns --pos 模式构造保证）"
          "——双臂/躯干/件全程随机身刚性平移。")

    cmd = [sys.executable, str(NAV / "pns_move_relative.py"),
           "--pos", f"{mid['x']:.4f}", f"{mid['y']:.4f}",
           "--speed", str(args.speed)]
    if not args.no_omni:
        cmd.append("--omni")
    if args.dry_run:
        cmd.append("--dry-run")
    print("+", " ".join(cmd), flush=True)
    if not args.yes and not args.dry_run:
        input("⚠ 底盘将带件平移（倒车为主，注意车尾盲区与两侧净空）。"
              "确认后回车…")
    t0 = time.time()
    rc = subprocess.call(cmd)
    dt = time.time() - t0
    if rc != 0:
        print(f"✗ 平移失败（rc={rc}，{dt:.1f}s）——件仍随原位姿，"
              "排查后可重跑", file=sys.stderr)
        return rc
    print(f"\n场景2步骤4 完成 ✓（{dt:.1f}s）——整机已平移至 middle，朝向未变")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
