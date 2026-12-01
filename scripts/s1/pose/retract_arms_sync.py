"""双臂真·同步恒高直线回撤（单流 14 关节共享时间轴，2026-11-27）。

需求：水平和垂直高度相对静止地收回，且双臂严格同步。
架构（前提全部 11-27 实测验证）：
  1. 两臂回撤直线各自采样（30Hz，TCP 匀速）——z 锁死、姿态锁死，恒高直线
     由构造保证；
  2. SDK inverse_kinematics 逐点求关节解（上一采样点作种子防解跳变），
     FK 回代验证每采样点 z 误差；关节连续性检查（防 IK 解翻转）——
     规划阶段零运动；
  3. 合并为一条 14 关节轨迹（右7+左7），单流 set_joint_commands_batch
     逐拍下发（每拍 1 点、tfs=dt=1/30s，R1×fr1 工作点同款）——双臂在
     同一时间轴上，硬件级同步。

⚠ 会真实运动双臂。前提：退出槽道直线无遮挡；急停可及。
依赖 service_motion_plan（IK 用，WORKING 模式在跑）。

用法：
  PYTHONPATH=/data/galbot/lib ~/miniforge3/envs/flash_pyrt311/bin/python \
      retract_arms_sync.py --dry-run                # 只规划打印，不运动
  ... retract_arms_sync.py --distance 0.05          # 首次探步 5cm
  ... retract_arms_sync.py --distance 0.15 --tcp-speed 0.04
"""
from __future__ import annotations

import argparse
import math
import sys
import time

import numpy as np

try:
    import galbot_sdk.s1 as gm
    from galbot_sdk.s1 import GalbotMotion, GalbotRobot, JointCommand, Trajectory, TrajectoryPoint
except ImportError:
    raise SystemExit("缺 galbot_sdk：PYTHONPATH=/data/galbot/lib 再跑")

CHAINS = ("right_arm", "left_arm")
ARM_NAMES = [f"right_arm_joint{i}" for i in range(1, 8)] + \
            [f"left_arm_joint{i}" for i in range(1, 8)]
HZ = 30.0
DT = 1.0 / HZ
TCP_SPEED = 0.05        # 末端进给 m/s
JOINT_STEP_CAP = 0.05   # 相邻采样点单关节最大差 rad（防 IK 解翻转/超速）
Z_TOL = 0.0015          # 采样点 FK z 与目标线偏差容限 m


def quat_to_mat(q):
    x, y, z, w = q
    n = math.sqrt(x*x + y*y + z*z + w*w)
    x, y, z, w = x/n, y/n, z/n, w/n
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w),   2*(x*z+y*w)],
                     [2*(x*y+z*w),   1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w),   2*(y*z+x*w),   1-2*(x*x+y*y)]])


def read_ee(motion, chain):
    st, pose = motion.get_end_effector_pose_on_chain(chain, "EndEffector", "base_link")
    if st != gm.MotionStatus.SUCCESS:
        raise RuntimeError(f"{chain} 末端位姿读取失败: {motion.status_to_string(st)}")
    return np.array(pose, dtype=float)


def pull_dir(pose):
    R = quat_to_mat(pose[3:7])
    d = R @ np.array([1.0, 0, 0])
    d[2] = 0.0
    n = np.linalg.norm(d)
    if n < 1e-6:
        raise RuntimeError("末端 x 轴接近竖直，无法定水平退向")
    return d / n


def ik_with_retry(motion, chain, tgt, seed):
    """单点 IK，跳变/失败重试 ≤3 次（求解器偶发翻分支，实测 11-27）。"""
    last = None
    for attempt in range(3):
        st, sol = motion.inverse_kinematics(
            tgt.tolist(), [chain], target_frame="EndEffector",
            reference_frame="base_link",
            initial_joint_positions={chain: seed} if seed is not None else {},
            enable_collision_check=True)
        if st != gm.MotionStatus.SUCCESS:
            last = f"IK 失败: {motion.status_to_string(st)}"
            continue
        q = np.array(sol[chain], dtype=float)
        if seed is not None:
            step = float(np.abs(q - seed).max())
            if step > JOINT_STEP_CAP:
                last = f"解跳变 {step:.3f}rad（j{int(np.abs(q-seed).argmax())+1}）"
                continue
        return q, None
    return None, last


def plan(motion, cur, dist, tcp_speed, common_dir, move_vec=None):
    """两臂直线采样 + 逐点 IK（带种子/重试/连续性/z 检查）→ 14 关节采样表。

    common_dir=True：双臂沿同一矢量运动 = 刚体平移，爪间距数学上严格
    不变（实测每臂各自朝向退会外八收缩 ~5mm/10cm）。move_vec 非空时
    直接指定 base 系运动方向（--dir right/left/forward/back 微调用）。
    """
    n = max(2, math.ceil(dist / tcp_speed * HZ))
    dt = dist / tcp_speed / n
    if move_vec is not None:
        dirs = {c: move_vec for c in CHAINS}
    else:
        own = {c: pull_dir(cur[c]) for c in CHAINS}
        if common_dir:
            v = own["right_arm"] + own["left_arm"]
            v = v / np.linalg.norm(v)
            dirs = {c: v for c in CHAINS}
        else:
            dirs = own
    q_prev = {}
    table = []
    z_err_max = 0.0
    j_step_max = 0.0
    for i in range(1, n + 1):
        s = dist * i / n
        row = []
        for c in CHAINS:
            tgt = cur[c].copy()
            if move_vec is not None:
                tgt[0:3] = cur[c][0:3] + move_vec * s   # --dir 语义=运动矢量，直接加
            else:
                tgt[0:3] = cur[c][0:3] - dirs[c] * s    # 默认回撤：pull_dir 指向料架，取负=退出
            q, err = ik_with_retry(motion, c, tgt, q_prev.get(c))
            if q is None:
                raise RuntimeError(f"{c}@s={s:.3f} {err}")
            if c in q_prev:
                step = float(np.abs(q - q_prev[c]).max())
                j_step_max = max(j_step_max, step)
            st2, fk = motion.forward_kinematics(
                f"{c}_end_effector_mount_link", "base_link", {c: q.tolist()})
            if st2 != gm.MotionStatus.SUCCESS:
                raise RuntimeError(f"FK 验证失败 {c}@s={s:.3f}")
            ze = abs(float(fk[2]) - tgt[2])
            z_err_max = max(z_err_max, ze)
            if ze > Z_TOL:
                raise RuntimeError(f"z 超差 {c}@s={s:.3f}: {ze*1000:.1f}mm > {Z_TOL*1000:.0f}mm")
            q_prev[c] = q
            row.append(q)
        table.append(np.concatenate(row))   # 14 关节
    return table, dt, j_step_max, z_err_max, dirs


GRIP_NAMES = ["right_gripper", "left_gripper"]


def stream_table(robot, table, dt, grip=None):
    """30Hz 单流下发 14 关节采样表（R1×fr1：每拍 1 点 tfs=dt）。返回 rc。
    grip=(width, speed, effort) 时每拍附带双爪关节（pyi：爪关节 position=
    宽度 m、velocity=速度帽、effort=夹持力上限，三字段均生效）；width 可传
    callable(t_s) 按拍计算。首次下发前自动 acquire+start 双爪控制器。"""
    nxt = time.perf_counter()
    t0 = nxt
    grip_started = False
    for i in range(len(table)):
        if grip is not None and not grip_started:
            for ctrl in ("right_gripper_ctrl", "left_gripper_ctrl"):
                robot.acquire_controller(ctrl)
                st = robot.start_controller(ctrl.replace("_ctrl", ""))
                if st is not None and getattr(st, "value", 0) != 0:
                    print(f"✗ {ctrl} start 失败：{st}", file=sys.stderr)
                    return 6
            grip_started = True
        if grip is not None:
            # 爪走 set_joint_commands 组接口（双爪一包 groups=命令序，推理线
            # send_grip_joint 同款 P6j 已验；批 Trajectory 混组=INVALID_INPUT
            # 实证 12-01）——tfs 与臂同参=同一时间轴同步
            w, gs, ge = grip
            wv = w(time.perf_counter() - t0) if callable(w) else float(w)
            grip_cmds = []
            for _ in GRIP_NAMES:
                c = JointCommand()
                c.position = wv
                c.velocity = float(gs)
                c.effort = float(ge)
                grip_cmds.append(c)
            stg = robot.set_joint_commands(grip_cmds, joint_groups=list(GRIP_NAMES),
                                           time_from_start_s=round(dt, 6))
            if stg is not None and getattr(stg, "value", 0) != 0:
                print(f"\n⚠ 爪下发@i={i} → {stg}，停发")
                return 4
        traj = Trajectory()
        traj.joint_names = ARM_NAMES
        p = TrajectoryPoint()
        p.time_from_start_second = round(dt, 6)
        vec = []
        for v in table[i]:
            c = JointCommand()
            c.position = float(v)
            c.velocity = c.acceleration = c.effort = 0.0
            vec.append(c)
        p.joint_command_vec = vec            # getter 返副本：整体赋值
        traj.points = [p]
        st = robot.set_joint_commands_batch(traj)
        if st is not None and getattr(st, "value", 0) != 0:
            print(f"\n⚠ batch@i={i} → {st}，停发")
            return 4
        nxt += DT
        slp = nxt - time.perf_counter()
        if slp > 0:
            time.sleep(slp)
        else:                                 # 迟到不追发，重锚节拍
            nxt = time.perf_counter()
    return 0


def main():
    ap = argparse.ArgumentParser(description="双臂真·同步恒高直线回撤（共享时间轴单流）")
    ap.add_argument("--distance", type=float, default=0.10, help="总回撤距离 m（默认 0.10）")
    ap.add_argument("--tcp-speed", type=float, default=TCP_SPEED, help=f"末端进给 m/s（默认 {TCP_SPEED}）")
    ap.add_argument("--own-dir", action="store_true",
                    help="各臂沿自身朝向退（默认=公共方向刚体平移，爪间距严格不变）")
    ap.add_argument("--dir", choices=["back", "forward", "left", "right"],
                    help="base 系运动方向（微调用；back=后退, right=−y, left=+y）。"
                         "指定后双臂沿该轴刚体平移，优先于 --own-dir")
    ap.add_argument("--dry-run", action="store_true", help="只规划打印，不运动")
    ap.add_argument("--yes", action="store_true", help="跳过回车确认")
    args = ap.parse_args()

    robot, motion = GalbotRobot(), GalbotMotion()
    try:
        if not robot.init(set()):
            print("✗ robot init 失败"); return 2
        if not motion.init():
            print("✗ motion init 失败（service_motion_plan 没跑？）"); return 2
        time.sleep(1)

        cur = {c: read_ee(motion, c) for c in CHAINS}
        print("当前末端（base_link）：")
        for c in CHAINS:
            print(f"  {c:9s} pos [{', '.join(f'{v:+.4f}' for v in cur[c][0:3])}]")

        t0 = time.monotonic()
        move_vec = None
        if args.dir:
            move_vec = {"back":    np.array([-1.0, 0.0, 0.0]),
                        "forward": np.array([1.0, 0.0, 0.0]),
                        "left":    np.array([0.0, 1.0, 0.0]),
                        "right":   np.array([0.0, -1.0, 0.0])}[args.dir]
        table, dt, j_step_max, z_err_max, dirs = plan(
            motion, cur, args.distance, args.tcp_speed,
            common_dir=not args.own_dir, move_vec=move_vec)
        n = len(table)
        print(f"\n规划完成（{time.monotonic()-t0:.1f}s，零运动）：")
        mode = (f"--dir {args.dir}" if move_vec is not None else
                ("公共方向(爪距不变)" if not args.own_dir else "各自朝向"))
        print(f"  模式={mode}  "
              f"运动矢量 [{dirs['right_arm'][0]:+.3f}, {dirs['right_arm'][1]:+.3f}]")
        print(f"  采样 {n} 点 @ {HZ:.0f}Hz  时长 {n*DT:.1f}s  "
              f"关节步峰值 {j_step_max*1000:.1f}mrad  z 误差峰值 {z_err_max*1000:.2f}mm")
        if args.dry_run:
            print("dry-run：不运动。")
            return 0
        if not args.yes:
            input(f"\n⚠ 双臂将同步直线回撤 {args.distance:.2f}m / {n*DT:.1f}s。"
                  "确认退出槽道无遮挡、急停可及后回车…")

        print("\n下发中…")
        rc = stream_table(robot, table, dt)

        time.sleep(0.5)                           # 末点走完
        if rc:
            return rc
        fin = {c: read_ee(motion, c) for c in CHAINS}
        print("\n完成。末端终位：")
        ok = True
        for c in CHAINS:
            dz = (fin[c][2] - cur[c][2]) * 1000
            print(f"  {c:9s} pos [{', '.join(f'{v:+.4f}' for v in fin[c][0:3])}]  "
                  f"z 总漂移 {dz:+.2f}mm")
            if abs(dz) > 5.0:
                ok = False
        print("z 高度保持 " + ("合格 ✓" if ok else "⚠ 超 5mm，检查"))
        return 0
    except KeyboardInterrupt:
        print("\n已中断（停发即停，轨迹走完当前拍即静止）", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"同步回撤失败：{exc}", file=sys.stderr)
        return 1
    finally:
        robot.request_shutdown()
        robot.wait_for_shutdown()
        robot.destroy()


if __name__ == "__main__":
    raise SystemExit(main())
