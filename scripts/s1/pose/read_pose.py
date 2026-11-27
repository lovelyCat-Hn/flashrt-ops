"""S1 全机位姿快照 → JSON（零运动只读）。

读全机 17 关节（get_joint_positions 指令系，rad；torso=升降高度 m）
+ 双夹爪宽度（get_gripper_state，m），存成与 ~/yuqiz/init/restore_pose.sh
同构的五段 JSON（两边脚本可直接互相喂）：

  [["left_arm",[7]], ["right_arm",[7]], ["head",[2]], ["torso",[1]], ["grippers",[2]]]

默认写脚本同目录 pose.json，每次运行覆盖更新（=刷新基线姿态）；
--output 另存别处。快照来自实测反馈，值必在限位内。

用法：
  PYTHONPATH=/data/galbot/lib ~/miniforge3/envs/flash_pyrt311/bin/python read_pose.py
  PYTHONPATH=/data/galbot/lib ~/miniforge3/envs/flash_pyrt311/bin/python read_pose.py --output /tmp/pose_a.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

try:
    from galbot_sdk.s1 import GalbotRobot
except ImportError:
    raise SystemExit("缺 galbot_sdk：PYTHONPATH=/data/galbot/lib 再跑")

GROUPS = (
    ("left_arm", tuple(f"left_arm_joint{i}" for i in range(1, 8))),
    ("right_arm", tuple(f"right_arm_joint{i}" for i in range(1, 8))),
    ("head", ("head_joint1", "head_joint2")),
    ("torso", ("torso_lift_joint1",)),
)
GRIPPERS = ("left_gripper", "right_gripper")
DEFAULT_OUT = Path(__file__).resolve().parent / "pose.json"


def main():
    ap = argparse.ArgumentParser(description="S1 全机位姿快照 → JSON（零运动只读）")
    ap.add_argument("--output", "-o", type=Path, default=DEFAULT_OUT,
                    help=f"输出 json 路径（默认 {DEFAULT_OUT}，每次覆盖更新）")
    args = ap.parse_args()

    robot = GalbotRobot()
    try:
        if not robot.init(set()):
            raise RuntimeError("SDK init 失败，请检查机器人状态服务")
        try:
            for group, names in GROUPS:
                sdk_names = robot.get_joint_names(True, [group])
                if sorted(sdk_names) != sorted(names):
                    raise RuntimeError(f"{group} 的 SDK 关节名与快照格式不一致：{sorted(sdk_names)}")

            all_names = [n for _, ns in GROUPS for n in ns]
            vals = robot.get_joint_positions(joint_names=all_names)
            if len(vals) != len(all_names):
                raise RuntimeError(f"读关节数不符：请 {len(all_names)} 得 {len(vals)}")
            if not all(math.isfinite(v) for v in vals):
                raise RuntimeError("关节读数含非有限值")

            snapshot, k = [], 0
            for group, names in GROUPS:
                row = [round(v, 6) for v in vals[k:k + len(names)]]
                snapshot.append([group, row])
                k += len(names)

            widths = []
            for name in GRIPPERS:
                g = robot.get_gripper_state(name)
                if not math.isfinite(g.width):
                    raise RuntimeError(f"{name} 开口宽度读数无效")
                widths.append(round(g.width, 6))
            snapshot.append(["grippers", widths])
        finally:
            robot.request_shutdown()
            robot.wait_for_shutdown()
            robot.destroy()
    except Exception as exc:
        print(f"读取位姿失败：{exc}", file=sys.stderr)
        return 1

    out = args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(snapshot, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, out)

    for group, row in snapshot:
        print(f"  {group:9s} [{', '.join(f'{v:+.4f}' for v in row)}]")
    print(f"已保存 → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
