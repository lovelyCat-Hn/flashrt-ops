"""S1 姿态库：单一 YAML 管理全部命名姿态（2026-11-30，JSON→YAML 应需求迁移）。

总文件 poses.yaml（本目录），每组姿态按组名直接索引，可直接改数值：
  poses:
    pick_1_warm:
      left_arm:  [0.98, -1.70, ...]   # 7 关节
      right_arm: [...]
      head:      [j1, j2]
      torso:     [高度 m]              # 升降柱，单位米
      grippers:  [左宽 m, 右宽 m]

restore/extract 时自动转换为 yuqiz restore_pose.sh 需要的五段 JSON，
安全链（URDF 限位闸/慢速/到位校验）原封不动。

子命令:
  save <名字>                     读当前位姿，写入/覆盖该 section
  show [名字]                     显示一个或全部 section
  extract <名字> [--out FILE]     导出 section 为独立五段 json（默认 /tmp）
  restore <名字> [--group G]      提取后调用 yuqiz restore_pose.sh 执行恢复
                                  （--group 透传：torso/right_arm/left_arm/head；
                                  --dry-run 只认首位，本工具已处理顺序）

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

import yaml

try:
    from galbot_sdk.s1 import GalbotRobot
except ImportError:
    GalbotRobot = None   # show/extract 不需要 SDK

POSES = Path(__file__).resolve().parent / "poses.yaml"
RESTORE_SH = Path.home() / "yuqiz" / "init" / "restore_pose.sh"
GROUP_ORDER = ("left_arm", "right_arm", "head", "torso", "grippers")


def now_iso():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def load_lib():
    if not POSES.is_file():
        return {"schema": 1, "updated": now_iso(), "poses": {}}
    data = yaml.safe_load(POSES.read_text(encoding="utf-8")) or {}
    data.setdefault("schema", 1)
    data.setdefault("poses", {})
    return data


def save_lib(data):
    data["updated"] = now_iso()
    tmp = POSES.with_suffix(".yaml.tmp")
    tmp.write_text(
        yaml.safe_dump(data, allow_unicode=True, sort_keys=False,
                       default_flow_style=None),
        encoding="utf-8")
    os.replace(tmp, POSES)


def rows_to_dict(rows):
    """五段行 [[组名,[值]],...] → {组名:[值]}（按固定组序）。"""
    return {g: list(v) for g, v in rows}


def dict_to_rows(d):
    """{组名:[值]} → 五段行（restore_pose.sh 需要的顺序与配对）。"""
    return [[g, list(d[g])] for g in GROUP_ORDER]


def snapshot_rows():
    """读真机全机位姿 → 五段行。"""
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
    ap = argparse.ArgumentParser(description="S1 姿态库（单一 YAML 管理）")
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
        data["poses"][args.name] = rows_to_dict(rows)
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
            print(yaml.safe_dump({args.name: poses[args.name]}, allow_unicode=True,
                                 sort_keys=False, default_flow_style=None))
            return 0
        for name, d in sorted(poses.items()):
            print(f"{name:24s} torso={d['torso'][0]:+.3f}m  "
                  f"右臂j1={d['right_arm'][0]:+.3f}  "
                  f"爪=[{d['grippers'][0]:.3f},{d['grippers'][1]:.3f}]")
        return 0

    if args.cmd in ("extract", "restore"):
        if args.name not in data["poses"]:
            print(f"没有 {args.name}（现有：{', '.join(sorted(data['poses']))}）", file=sys.stderr)
            return 6
        rows = dict_to_rows(data["poses"][args.name])
        out = Path(args.out) if getattr(args, "out", None) else Path(f"/tmp/pose_{args.name}.json")
        out.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
        if args.cmd == "extract":
            print(out)
            return 0
        if not RESTORE_SH.is_file():
            print(f"找不到 {RESTORE_SH}", file=sys.stderr)
            return 5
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
