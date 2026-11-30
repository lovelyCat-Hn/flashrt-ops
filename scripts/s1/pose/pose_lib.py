"""S1 姿态库：单一 JSON 管理全部命名姿态（2026-11-30）。

总文件 poses.json（本目录），结构：
  {"schema": 1, "updated": "...",
   "poses": {"<名字>": [五段位姿行], ...}}
每个 section 的值 = 与 yuqiz restore_pose.sh 完全同构的五段格式
（[["left_arm",[7]], ["right_arm",[7]], ["head",[2]], ["torso",[1]], ["grippers",[2]]]），
restore 时自动提取为独立临时文件喂给它——安全链（URDF 限位闸/慢速/到位
校验）原封不动。

子命令:
  save <名字>                     读当前位姿，写入/覆盖该 section
  show [名字]                     显示一个或全部 section
  extract <名字> [--out FILE]     导出 section 为独立五段 json（默认 /tmp）
  restore <名字> [--group G]      提取后调用 yuqiz restore_pose.sh 执行恢复
                                  （--group 透传：torso/right_arm/left_arm/head）

用法（PYTHONPATH=/data/galbot/lib flash_pyrt311）：
  python pose_lib.py save pick_1_rotate_ready
  python pose_lib.py restore pick_1_lift --group torso
  python pose_lib.py show
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

try:
    from galbot_sdk.s1 import GalbotRobot
except ImportError:
    GalbotRobot = None   # show/extract 不需要 SDK

POSES = Path(__file__).resolve().parent / "poses.json"
RESTORE_SH = Path.home() / "yuqiz" / "init" / "restore_pose.sh"
GROUPS = ("left_arm", "right_arm", "head", "torso", "grippers")


def now_iso():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def load_lib():
    if not POSES.is_file():
        return {"schema": 1, "updated": now_iso(), "poses": {}}
    data = json.loads(POSES.read_text(encoding="utf-8"))
    data.setdefault("schema", 1)
    data.setdefault("poses", {})
    return data


def save_lib(data):
    data["updated"] = now_iso()
    tmp = POSES.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, POSES)


def snapshot_rows():
    """读真机全机位姿 → 五段行（同 read_pose.py 口径）。"""
    robot = GalbotRobot()
    try:
        if not robot.init(set()):
            raise RuntimeError("SDK init 失败")
        try:
            groups = (
                ("left_arm", tuple(f"left_arm_joint{i}" for i in range(1, 8))),
                ("right_arm", tuple(f"right_arm_joint{i}" for i in range(1, 8))),
                ("head", ("head_joint1", "head_joint2")),
                ("torso", ("torso_lift_joint1",)),
            )
            all_names = [n for _, ns in groups for n in ns]
            vals = robot.get_joint_positions(joint_names=all_names)
            rows, k = [], 0
            for g, ns in groups:
                rows.append([g, [round(v, 6) for v in vals[k:k + len(ns)]]])
                k += len(ns)
            widths = []
            for name in ("left_gripper", "right_gripper"):
                g = robot.get_gripper_state(name)
                widths.append(round(g.width, 6))
            rows.append(["grippers", widths])
            return rows
        finally:
            robot.request_shutdown()
            robot.wait_for_shutdown()
            robot.destroy()
    except Exception as exc:
        print(f"读取位姿失败：{exc}", file=sys.stderr)
        return None


def main():
    ap = argparse.ArgumentParser(description="S1 姿态库（单一 JSON 管理）")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("save", help="读当前位姿写入/覆盖 section")
    p.add_argument("name")

    p = sub.add_parser("show", help="显示全部或指定 section")
    p.add_argument("name", nargs="?")

    p = sub.add_parser("extract", help="导出 section 为独立五段 json")
    p.add_argument("name")
    p.add_argument("--out", default=None)

    p = sub.add_parser("restore", help="提取 section 并调用 restore_pose.sh 执行")
    p.add_argument("name")
    p.add_argument("--group", default=None,
                   help="透传 restore_pose.sh（torso/right_arm/left_arm/head）")
    p.add_argument("--dry-run", action="store_true", help="透传 restore_pose.sh --dry-run")

    args = ap.parse_args()
    data = load_lib()

    if args.cmd == "save":
        if GalbotRobot is None:
            print("缺 galbot_sdk：PYTHONPATH=/data/galbot/lib 再跑", file=sys.stderr)
            return 1
        rows = snapshot_rows()
        if rows is None:
            return 1
        old = "（覆盖）" if args.name in data["poses"] else "（新建）"
        data["poses"][args.name] = rows
        save_lib(data)
        print(f"已保存 {args.name}{old} → {POSES}")
        for g, v in rows:
            print(f"  {g:9s} [{', '.join(f'{x:+.4f}' for x in v)}]")
        return 0

    if args.cmd == "show":
        poses = data["poses"]
        if args.name:
            if args.name not in poses:
                print(f"没有 {args.name}（现有：{', '.join(sorted(poses))}）", file=sys.stderr)
                return 6
            print(json.dumps({args.name: poses[args.name]}, ensure_ascii=False, indent=2))
            return 0
        for name, rows in sorted(poses.items()):
            vals = {g: v for g, v in rows}
            print(f"{name:24s} torso={vals['torso'][0]:+.3f}m  "
                  f"右臂j1={vals['right_arm'][0]:+.3f}  "
                  f"爪=[{vals['grippers'][0]:.3f},{vals['grippers'][1]:.3f}]  "
                  f"共 {len(poses)} 项之一")
        return 0

    if args.cmd == "extract":
        if args.name not in data["poses"]:
            print(f"没有 {args.name}（现有：{', '.join(sorted(data['poses']))}）", file=sys.stderr)
            return 6
        out = Path(args.out) if args.out else Path(f"/tmp/pose_{args.name}.json")
        out.write_text(json.dumps(data["poses"][args.name], indent=2) + "\n", encoding="utf-8")
        print(out)
        return 0

    if args.cmd == "restore":
        if args.name not in data["poses"]:
            print(f"没有 {args.name}（现有：{', '.join(sorted(data['poses']))}）", file=sys.stderr)
            return 6
        if not RESTORE_SH.is_file():
            print(f"找不到 {RESTORE_SH}", file=sys.stderr)
            return 5
        out = Path(f"/tmp/pose_{args.name}.json")
        out.write_text(json.dumps(data["poses"][args.name], indent=2) + "\n", encoding="utf-8")
        cmd = [str(RESTORE_SH)]
        if args.dry_run:
            cmd += ["--dry-run"]            # restore_pose.sh 只认首位
        if args.group:
            cmd += ["--group", args.group]
        cmd += [str(out)]
        print("+", " ".join(cmd))
        return subprocess.call(cmd)


if __name__ == "__main__":
    raise SystemExit(main())
