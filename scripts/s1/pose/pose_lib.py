"""S1 姿态库：单一 YAML 管理全部命名姿态（2026-11-30，JSON→YAML 应需求迁移）。

总文件 poses.yaml（本目录），每组姿态按组名直接索引，可直接改数值：
  poses:
    pick_1_warm:
      left_arm:  [0.98, -1.70, ...]   # 7 关节
      right_arm: [...]
      head:      [j1, j2]
      torso:     [高度 m]              # 升降柱，单位米
      grippers:  [左宽 m, 右宽 m]

restore/extract 兼容输出 yuqiz 五段 JSON（extract 供外部工具）；restore 的 head/torso/grippers 走 SDK 就地恢复（12-14 收编 yuqiz restore_pose.sh——bot-echo 等无 yuqiz 的机器也能跑），--sh 强制旧路径
安全链（URDF 限位闸/慢速/到位校验）原封不动。

子命令:
  save <名字>                     读当前位姿，写入/覆盖该 section
  show [名字]                     显示一个或全部 section
  extract <名字> [--out FILE]     导出 section 为独立五段 json（默认 /tmp）
  restore <名字> [--group G]      双臂=关节流同步；head/torso/grippers=SDK 就地恢复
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

import numpy as np
import yaml

for _p in ("/data/galbot/lib", "/userdata/update/manual_update/lib"):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from galbot_sdk.s1 import GalbotRobot
except ImportError:
    GalbotRobot = None   # show/extract 不需要 SDK

POSES = Path(__file__).resolve().parent / "poses.yaml"
RESTORE_SH = Path.home() / "yuqiz" / "init" / "restore_pose.sh"
GROUP_ORDER = ("left_arm", "right_arm", "head", "torso", "grippers")


def load_lib():
    if not POSES.is_file():
        return {"schema": 1, "poses": {}}
    data = yaml.safe_load(POSES.read_text(encoding="utf-8")) or {}
    data.setdefault("schema", 1)
    data.setdefault("poses", {})
    return data


def save_lib(data):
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


def restore_arms_stream(pose, group_plan, speed=0.5, dry_run=False, yes=False,
                        robot=None):
    """双臂关节流同步复位（12-02）：14 关节一条 30Hz 单流同时到位，替代
    restore_pose.sh 逐组慢复位。smoothstep 速度规划，到位后回读校验。
    robot=None 时自建会话并销毁；传入外部会话则不管理生命周期（mirror
    子命令单会话贯穿用——destroy 后立即重 init 会失败，12-03 实证）。"""
    from galbot_sdk.s1 import GalbotRobot          # 懒加载：show/extract 不依赖 SDK
    from retract_arms_sync import stream_table     # 同目录工具链同款下发

    own = robot is None
    if own:
        robot = GalbotRobot()
        if not robot.init(set()):
            print("✗ robot init 失败")
            return 2
    try:
        names_all = [f"right_arm_joint{i}" for i in range(1, 8)] + \
                    [f"left_arm_joint{i}" for i in range(1, 8)]
        q0 = np.array(robot.get_joint_positions(joint_names=names_all), dtype=float)
        q1 = q0.copy()
        idx = {"right_arm": slice(0, 7), "left_arm": slice(7, 14)}
        for g in group_plan:
            q1[idx[g]] = np.array(pose[g], dtype=float)
        delta = float(np.abs(q1 - q0).max())
        dur = max(0.5, delta / speed)
        n = max(2, int(dur * 30))
        table = []
        for i in range(1, n + 1):
            s = i / n
            s = s * s * (3.0 - 2.0 * s)            # smoothstep 加减速
            table.append(q0 + (q1 - q0) * s)
        print(f"双臂流式复位：最大关节差 {delta:.3f} rad @ {speed} rad/s → "
              f"{n} 点 @30Hz（{n/30:.1f}s）")
        if dry_run:
            print("dry-run：不运动。")
            return 0
        if not yes:
            input("⚠ 双臂将同步复位到存档姿态。确认无遮挡、急停可及后回车…")

        for c in ("right_arm_pvt_ctrl", "left_arm_pvt_ctrl"):
            robot.acquire_controller(c)
            st = robot.start_controller(c.replace("_pvt_ctrl", ""))
            if st is not None and getattr(st, "value", 0) != 0:
                print(f"✗ {c} start 失败：{st}", file=sys.stderr)
                return 6
        print("下发中…")
        rc = stream_table(robot, table, 1.0 / 30.0)
        if rc:
            return rc
        time.sleep(0.5)
        fin = np.array(robot.get_joint_positions(joint_names=names_all), dtype=float)
        err = np.abs(fin - q1)
        for g in group_plan:
            print(f"  {g:9s} 到位误差峰值 {err[idx[g]].max()*1000:.1f} mrad")
        ok = err.max() <= 0.02
        print("复位 " + ("合格 ✓" if ok else "⚠ 超差 >20mrad，检查"))
        return 0 if ok else 5
    finally:
        if own:
            robot.request_shutdown()
            robot.wait_for_shutdown()
            robot.destroy()


def mirror_grip_send(robot, fix_g, mov_g, width):
    """爪宽镜像下发：动爪单组接口到基准爪宽度（20Hz 保持 1s 确保到位）。"""
    try:
        from galbot_sdk.s1 import JointCommand
    except ImportError:
        print("缺 JointCommand", file=sys.stderr)
        return 1
    ctrl = mov_g + "_ctrl"
    st_a = robot.acquire_controller(ctrl)
    st_s = robot.start_controller(ctrl.replace("_ctrl", ""))
    print(f"[ctrl] {ctrl}: acquire={st_a} start={st_s}")
    if st_s is not None and getattr(st_s, "value", 0) != 0:
        print("✗ 爪控制器 start 失败", file=sys.stderr)
        return 6
    c = JointCommand()
    c.position, c.velocity, c.effort = float(width), 0.05, 30.0
    nxt = time.perf_counter()
    t_end = time.perf_counter() + 1.0
    while True:
        st = robot.set_joint_commands([c], joint_groups=[mov_g],
                                      time_from_start_s=round(0.05, 6))
        if st is not None and getattr(st, "value", 0) != 0:
            print(f"✗ 爪下发失败：{st}", file=sys.stderr)
            return 4
        if time.perf_counter() >= t_end:
            break
        nxt += 0.05
        slp = nxt - time.perf_counter()
        if slp > 0:
            time.sleep(slp)
        else:
            nxt = time.perf_counter()
    time.sleep(0.3)
    fin = float(robot.get_gripper_state(mov_g).width)
    d = abs(fin - width) * 1000
    print(f"爪宽镜像完成：{mov_g} → {fin * 1000:.1f}mm（目标 {width * 1000:.1f}mm，"
          f"差 {d:.1f}mm）" + (" ✓" if d <= 2.0 else " ⚠ 未到位"))
    return 0 if d <= 2.0 else 5


HEAD_JOINTS = ("head_joint1", "head_joint2")
GRIP_ORDER = ("left_gripper", "right_gripper")


def restore_group_sdk(robot, group, values):
    """head/torso/grippers 的 SDK 就地恢复（12-14 收编 yuqiz restore_pose.sh：
    bot-echo 等无 yuqiz 机器不再依赖外部脚本）。语义对齐原 sh：body 组
    blocking 限速 0.2rad/s 超时 45s；爪 set_gripper_command 0.03m/s/5N·m。
    控制器两级尝试（*_pvt_ctrl 全名→组名）；到位后回读校验。返回 rc。"""
    import time as _t
    if group == "head":
        names, vals = list(HEAD_JOINTS), [float(v) for v in values]
        if len(vals) != 2:
            print(f"✗ head 需要 2 个关节值，收到 {len(vals)}", file=sys.stderr)
            return 3
        label = "head"
    elif group == "torso":
        names, vals = ["torso_lift_joint1"], [float(values[0])]
        label = "torso"
    elif group == "grippers":
        names, vals = list(GRIP_ORDER), [float(v) for v in values]
        if len(vals) != 2:
            print(f"✗ grippers 需要 左、右 两个宽度，收到 {len(vals)}",
                  file=sys.stderr)
            return 3
        label = "grippers"
    else:
        print(f"✗ SDK 路径不支持组 {group}", file=sys.stderr)
        return 3

    if group != "grippers":
        done = False
        for acq in (f"{label}_pvt_ctrl", None):
            try:
                if acq:
                    print(f"[{label}] acquire {acq} → "
                          f"{robot.acquire_controller(acq)}")
                st_s = robot.start_controller(label)
                print(f"[{label}] start → {st_s}")
                if not str(st_s).startswith("ControlStatus.SUCCESS"):
                    continue
                st = robot.set_joint_positions(vals, joint_names=names,
                                               is_blocking=True,
                                               speed_rad_s=0.2, timeout_s=45.0)
                print(f"[{label}] SDK 复位 → {st}")
                if str(st).startswith("ControlStatus.SUCCESS"):
                    cur = robot.get_joint_positions(joint_names=names)
                    err = max(abs(float(a) - float(b))
                              for a, b in zip(cur, vals))
                    print(f"  {label} 到位误差峰值 {err*1000:.1f} mm"
                          if label == "torso" else
                          f"  {label} 到位误差峰值 {err*1000:.1f} mrad")
                    done = err <= (0.005 if label == "torso" else 0.03)
                break
            except Exception as exc:
                print(f"[{label}] SDK 路径异常（{acq}）：{exc}", file=sys.stderr)
        return 0 if done else 5
    # 爪：逐爪 set_gripper_command（blocking）
    for name, w in zip(names, vals):
        try:
            st = robot.set_gripper_command(name, w, 0.03, 5.0, True)
            print(f"[{name}] SDK 复位宽度 {w*1000:.1f}mm → {st}")
            if not str(st).startswith("ControlStatus.SUCCESS"):
                return 6
        except Exception as exc:
            print(f"[{name}] SDK 爪路径异常：{exc}", file=sys.stderr)
            return 6
    _t.sleep(0.4)
    for name, w in zip(names, vals):
        try:
            cur = float(robot.get_gripper_state(name).width)
            print(f"  {name} 回读 {cur*1000:.1f}mm（目标 {w*1000:.1f}）")
        except Exception:
            pass
    return 0


def stream_torso(robot, target, cruise=0.2, acc=0.05, hz=30.0, tol=0.005,
                 hold_s=0.6, timeout_s=60.0):
    """躯干梯形流式抬落（12-20）：restore_group_sdk 的单发阻塞指令加速度在
    SDK 内部不可控，带载起步太冲；本函数 30Hz 逐拍下发目标高度，梯形
    速度曲线（加速度自控）。控制器两级尝试同 restore_group_sdk。
    返回 rc：0=到位（|h−target|≤tol），5=控制器/超时失败。"""
    import math as _m
    import time as _t
    names = ["torso_lift_joint1"]
    ok_ctrl = False
    for acq in ("torso_pvt_ctrl", None):
        try:
            if acq:
                print(f"[torso] acquire {acq} → {robot.acquire_controller(acq)}")
            st_s = robot.start_controller("torso")
            print(f"[torso] start → {st_s}")
            if not str(st_s).startswith("ControlStatus.SUCCESS"):
                continue
            ok_ctrl = True
            break
        except Exception as exc:
            print(f"[torso] 控制器路径异常（{acq}）：{exc}", file=sys.stderr)
    if not ok_ctrl:
        return 5

    h0 = float(robot.get_joint_positions(joint_names=names)[0])
    d = float(target) - h0
    ad = abs(d)
    if ad < 1e-6:
        return 0
    sign = 1.0 if d > 0 else -1.0
    a = max(0.005, float(acc))
    vmax = max(0.01, float(cruise))
    d_acc = vmax * vmax / (2.0 * a)
    if 2.0 * d_acc >= ad:            # 三角形剖面（行程短/加速度小）
        t_peak = _m.sqrt(ad / a)
        T = 2.0 * t_peak
        peak = a * t_peak
    else:                            # 梯形
        t_a = vmax / a
        T = ad / vmax + vmax / a
    print(f"[torso] 流式规划：行程 {ad*1000:.0f}mm 巡航 {vmax} 加速度 {a} m/s²"
          + (f"（三角剖面 峰速 {peak:.2f}）" if 2.0 * d_acc >= ad
             else f"（梯形 加速段 {t_a:.1f}s）")
          + f" 总时长 {T:.1f}s", flush=True)

    def h_at(el):
        el = min(max(el, 0.0), T)
        if 2.0 * d_acc >= ad:
            if el < t_peak:
                s = 0.5 * a * el * el
            else:
                s = ad - 0.5 * a * (T - el) ** 2
        else:
            if el < t_a:
                s = 0.5 * a * el * el
            elif el < T - t_a:
                s = 0.5 * a * t_a * t_a + vmax * (el - t_a)
            else:
                s = ad - 0.5 * a * (T - el) ** 2
        return h0 + sign * s

    t0 = _t.perf_counter()
    nxt = t0
    dt = 1.0 / hz
    done_at = None
    while True:
        el = _t.perf_counter() - t0
        if el > timeout_s:
            print(f"[torso] ✗ 流式超时（{timeout_s:.0f}s）", file=sys.stderr)
            return 5
        h = h_at(el)
        robot.set_joint_positions([h], joint_names=names, is_blocking=False,
                                  speed_rad_s=max(vmax, 2 * a), timeout_s=1.0)
        cur = float(robot.get_joint_positions(joint_names=names)[0])
        if abs(cur - float(target)) <= tol:
            if done_at is None:
                done_at = el
            if el - done_at >= hold_s:
                break
        else:
            done_at = None
        nxt += dt
        slp = nxt - _t.perf_counter()
        if slp > 0:
            _t.sleep(slp)
        else:
            nxt = _t.perf_counter()
    fin = float(robot.get_joint_positions(joint_names=names)[0])
    print(f"[torso] 流式到位：终高 {fin:.3f} m（差 {abs(fin-target)*1000:.1f}mm）",
          flush=True)
    return 0 if abs(fin - float(target)) <= tol else 5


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

    p = sub.add_parser("restore", help="复位存档姿态（双臂=关节流同步；其余组=restore_pose.sh）")
    p.add_argument("name")
    p.add_argument("--group", default=None,
                   help="只恢复该组（right_arm/left_arm 走流式；torso/head 透传 sh）")
    p.add_argument("--dry-run", action="store_true", help="只打印方案，不运动")
    p.add_argument("--speed", type=float, default=0.5,
                   help="双臂流式复位的关节速度 rad/s（默认 0.5）")
    p.add_argument("--yes", action="store_true", help="跳过回车确认")
    p.add_argument("--sh", action="store_true", help="强制走旧 yuqiz restore_pose.sh（缺省=SDK 就地恢复，无需 yuqiz）")

    p = sub.add_parser("mirror",
                       help="单臂镜像：一臂关节值取负对齐另一臂（pose.json 对称关系，固定臂不动）")
    p.add_argument("--to", choices=["left", "right"], default="left",
                   help="被镜像的臂（默认 left=左臂对齐到右臂的镜像位，右臂保持不动）")
    p.add_argument("--speed", type=float, default=0.3, help="关节速度 rad/s（默认 0.3）")
    p.add_argument("--keep-grip", action="store_true",
                   help="不镜像爪宽（默认=臂到位后把基准爪宽度同步到动爪）")
    p.add_argument("--dry-run", action="store_true", help="只打印方案，不运动")
    p.add_argument("--yes", action="store_true", help="跳过回车确认")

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
        section = rows_to_dict(rows)
        prev_use = data["poses"].get(args.name, {}).get("use")
        if prev_use:
            section = {"use": prev_use, **section}   # 覆盖快照时保留用途标注
        else:
            section = {"use": ["right_arm", "left_arm"], **section}  # 新建默认双臂（restore 不动 torso/head）
        data["poses"][args.name] = section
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
            print(f"{name:24s} use={'/'.join(d.get('use', ['全量'])):28s} "
                  f"torso={d['torso'][0]:+.3f}m  "
                  f"右臂j1={d['right_arm'][0]:+.3f}  "
                  f"爪=[{d['grippers'][0]:.3f},{d['grippers'][1]:.3f}]")
        return 0

    if args.cmd == "mirror":
        if GalbotRobot is None:
            print("缺 galbot_sdk：PYTHONPATH=/data/galbot/lib 再跑", file=sys.stderr)
            return 1
        names = [f"right_arm_joint{i}" for i in range(1, 8)] + \
                [f"left_arm_joint{i}" for i in range(1, 8)]
        robot = GalbotRobot()
        try:
            if not robot.init(set()):
                print("✗ robot init 失败", file=sys.stderr)
                return 2
            q = np.array(robot.get_joint_positions(joint_names=names), dtype=float)
            qr, ql = q[:7], q[7:]
            if args.to == "left":
                src, plan = qr, ["left_arm"]
                pose = {"right_arm": qr.tolist(), "left_arm": (-qr).tolist()}
                tgt = -qr
            else:
                src, plan = ql, ["right_arm"]
                pose = {"left_arm": ql.tolist(), "right_arm": (-ql).tolist()}
                tgt = -ql
            moving = "left_arm" if args.to == "left" else "right_arm"
            fixed = "right_arm" if args.to == "left" else "left_arm"
            print(f"镜像：{moving} ← −({fixed} 当前值)")
            print(f"  {fixed:9s} [{' '.join(f'{v:+.4f}' for v in src)}]（保持不动）")
            print(f"  {moving:9s} 目标 [{' '.join(f'{v:+.4f}' for v in tgt)}]")
            # 爪宽镜像（12-18）：动爪 ← 基准爪当前宽度，臂到位后下发；
            # --keep-grip 跳过。空手工具语义下无件开合无害（effort 封顶）
            grip_job = None
            if not args.keep_grip:
                fix_g = ("left" if fixed == "left_arm" else "right") + "_gripper"
                mov_g = ("left" if moving == "left_arm" else "right") + "_gripper"
                try:
                    wf = float(robot.get_gripper_state(fix_g).width)
                    wm = float(robot.get_gripper_state(mov_g).width)
                    grip_job = (fix_g, mov_g, wf, wm)
                except Exception as exc:
                    print(f"⚠ 爪宽读取失败（本次跳过爪镜像）：{exc}", file=sys.stderr)
            if grip_job is not None:
                _, _, wf, wm = grip_job
                print(f"  爪宽镜像：{mov_g} {wm * 1000:.1f}mm → {wf * 1000:.1f}mm"
                      f"（{'闭' if wf < wm else '开'}{abs(wm - wf) * 1000:.1f}mm）"
                      + ("（dry-run 不下发）" if args.dry_run else ""))
            if not args.dry_run and not args.yes:
                input(f"⚠ {moving} 将移动到镜像位（大范围单臂动作）。"
                      "确认双臂空手（带件禁用）、无遮挡、急停可及后回车…")
            rc = restore_arms_stream(pose, plan, speed=args.speed,
                                     dry_run=args.dry_run, yes=True, robot=robot)
            if rc == 0 and grip_job is not None and not args.dry_run:
                _, mov_g, wf, _ = grip_job
                rc = mirror_grip_send(robot, grip_job[0], mov_g, wf)
            return rc
        finally:
            robot.request_shutdown()
            robot.wait_for_shutdown()
            robot.destroy()

    if args.cmd in ("extract", "restore"):
        if args.name not in data["poses"]:
            print(f"没有 {args.name}（现有：{', '.join(sorted(data['poses']))}）", file=sys.stderr)
            return 6
        pose = data["poses"][args.name]
        rows = dict_to_rows(pose)
        out = Path(args.out) if getattr(args, "out", None) else Path(f"/tmp/pose_{args.name}.json")
        out.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
        if args.cmd == "extract":
            print(out)
            return 0

        # 恢复组决策：--group 显式指定 > 姿态自带的 use 标注 > 全量
        # 多组按 use 顺序逐组恢复；sh 全量语义=不带 --group，SDK 路径
        # 必须展开成具体组（否则双臂会漏掉）
        if args.group:
            group_plan = [args.group]
        elif pose.get("use"):
            group_plan = list(pose["use"])
        elif args.sh:
            group_plan = [None]   # 旧 sh 路径保留「不带 --group=全量」语义
        else:
            group_plan = [g for g in ("right_arm", "left_arm", "head", "torso",
                                      "grippers") if g in pose]
            if not group_plan:
                print(f"✗ {args.name} 里没有任何可恢复组", file=sys.stderr)
                return 6

        # 双臂组抽出来走 14 关节同步流（12-04 修：use 含 torso 时旧逻辑整包
        # 掉进 sh 逐组路径=双臂一前一后单独恢复），其余组仍按顺序走 sh
        arm_groups = [g for g in group_plan if g in ("right_arm", "left_arm")]
        other_groups = [g for g in group_plan if g not in ("right_arm", "left_arm")]

        print(f"恢复 {args.name}，组序：{' → '.join(g or '全量' for g in group_plan)}"
              + ("（dry-run）" if args.dry_run else ""))
        # 单 SDK 会话贯穿（12-04）：臂流+torso 直控共用一会话（destroy 后
        # 同进程不可重 init）
        need_sdk = not args.sh and not args.dry_run and \
            (bool(arm_groups) or bool(other_groups))
        robot = None
        try:
            if need_sdk:
                if GalbotRobot is None:
                    print("缺 galbot_sdk：PYTHONPATH=/data/galbot/lib 再跑",
                          file=sys.stderr)
                    return 1
                robot = GalbotRobot()
                if not robot.init(set()):
                    print("✗ robot init 失败", file=sys.stderr)
                    return 2
            if not args.sh and arm_groups:
                # 双臂 → 关节流同步复位（一条 14 关节流同时到位，快于逐组 sh）
                rc = restore_arms_stream(pose, arm_groups, speed=args.speed,
                                         dry_run=args.dry_run, yes=args.yes,
                                         robot=robot)
                if rc != 0:
                    return rc
            torso_sdk_done = False
            if not args.sh and not args.dry_run and "torso" in other_groups \
                    and "torso" in pose:
                # torso SDK 快速复位（s1_warm 同款 blocking 限速 0.2，省去
                # restore_pose.sh 逐组慢路径）；控制器两级尝试，失败回退 sh
                for acq_name in ("torso_pvt_ctrl", None):
                    try:
                        if acq_name:
                            st_a = robot.acquire_controller(acq_name)
                            print(f"[torso] acquire {acq_name} → {st_a}")
                        st_s = robot.start_controller("torso")
                        print(f"[torso] start torso → {st_s}")
                        if not str(st_s).startswith("ControlStatus.SUCCESS"):
                            continue
                        st = robot.set_joint_positions(
                            [float(pose["torso"][0])],
                            joint_names=["torso_lift_joint1"],
                            is_blocking=True, speed_rad_s=0.2, timeout_s=45.0)
                        print(f"[torso] SDK 快速复位 → {st}")
                        if str(st).startswith("ControlStatus.SUCCESS"):
                            cur = robot.get_joint_positions(
                                joint_names=["torso_lift_joint1"])
                            err = abs(float(cur[0]) - float(pose["torso"][0])) * 1000
                            print(f"  torso 到位误差 {err:.1f} mm")
                            torso_sdk_done = err <= 5.0
                        break
                    except Exception as exc:
                        print(f"[torso] SDK 快速路径异常（{acq_name}）：{exc}",
                              file=sys.stderr)
                if not torso_sdk_done:
                    print("[torso] SDK 快速路径未成，回退 restore_pose.sh",
                          file=sys.stderr)
            for g in other_groups:
                if g == "torso" and torso_sdk_done:
                    print("── torso 已由 SDK 快速路径复位，跳过")
                    continue
                if args.dry_run:
                    vals = pose.get(g) if g else None
                    print(f"（dry-run）{g or '全量'} 目标 {vals}")
                    continue
                rc = None
                if not args.sh and g:
                    rc = restore_group_sdk(robot, g, pose[g])
                    if rc != 0:
                        print(f"[{g}] SDK 路径失败 rc={rc}，回退 restore_pose.sh",
                              file=sys.stderr)
                if rc is None or rc != 0:
                    if not RESTORE_SH.is_file():
                        if args.sh:
                            print(f"找不到 {RESTORE_SH}（--sh 需 yuqiz）",
                                  file=sys.stderr)
                        elif g is None:
                            print("✗ 全量恢复需 yuqiz restore_pose.sh 或改用"
                                  " --group 指定组（SDK 路径）", file=sys.stderr)
                        else:
                            print(f"✗ {g} SDK 与 restore_pose.sh 双双不可用",
                                  file=sys.stderr)
                        return 5
                    cmd = [str(RESTORE_SH)]
                    if args.dry_run:
                        cmd += ["--dry-run"]    # restore_pose.sh 只认首位
                    if g:
                        cmd += ["--group", g]
                    cmd += [str(out)]
                    print("+", " ".join(cmd), flush=True)
                    rc = subprocess.call(cmd)
                if rc != 0:
                    print(f"✗ {g or '全量'} 恢复失败（rc={rc}），后续组中止",
                          file=sys.stderr)
                    return rc
        finally:
            if robot is not None:
                robot.request_shutdown()
                robot.wait_for_shutdown()
                robot.destroy()
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
