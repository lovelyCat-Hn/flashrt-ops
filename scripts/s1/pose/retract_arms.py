"""双臂同步恒高直线回撤（从料架槽道原路拉出，2026-11-27）。

需求语义：末端沿自身水平指向**直线**后退（move_line 笛卡尔运动），
**z 高度全程锁死**（每步目标 z=当前读数 z，步后实测漂移回报），
**双臂同时启动**（两次 set_end_effector_pose is_blocking=False 背靠背
下发），整段分小步推进（默认 0.05m/步）——joint 空间回放做不到这些。

依赖 service_motion_plan（WORKING 模式在跑）。帧名实测坑（G1 同款）：
GET 必须走 get_end_effector_pose_on_chain，SET 用链名直传。

⚠ 会真实运动双臂。前提（现场人工确认）：
  1) 退出槽道为直线无遮挡；2) 规划器碰撞世界不含货架（仅自碰撞+手动
  障碍），槽道安全靠"原路直线退出"这个几何事实保证；3) 急停可及。

用法：
  PYTHONPATH=/data/galbot/lib ~/miniforge3/envs/flash_pyrt311/bin/python \
      retract_arms.py --dry-run                # 只读当前位姿并算目标
  ... retract_arms.py --distance 0.05          # 首次探步：只退 5cm 看漂移
  ... retract_arms.py --distance 0.20 --yes    # 确认后一次退 20cm（仍分步）
"""
from __future__ import annotations

import argparse
import math
import sys
import time

import numpy as np

try:
    import galbot_sdk.s1 as gm
    from galbot_sdk.s1 import GalbotMotion, GalbotRobot, Parameter
except ImportError:
    raise SystemExit("缺 galbot_sdk：PYTHONPATH=/data/galbot/lib 再跑")

CHAINS = ("right_arm", "left_arm")
STEP = 0.05            # 每小步回撤长度 m
TOL = 0.010            # 单步到位判定 m
STEP_TIMEOUT_S = 30.0  # 单步超时


def quat_to_mat(q):
    x, y, z, w = q
    n = math.sqrt(x*x + y*y + z*z + w*w)
    x, y, z, w = x/n, y/n, z/n, w/n
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w),   2*(x*z+y*w)],
        [2*(x*y+z*w),   1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w),   2*(y*z+x*w),   1-2*(x*x+y*y)]])


def read_ee(motion, chain):
    st, pose = motion.get_end_effector_pose_on_chain(chain, "EndEffector", "base_link")
    if st != gm.MotionStatus.SUCCESS:
        raise RuntimeError(f"{chain} 末端位姿读取失败: {motion.status_to_string(st)}")
    return np.array(pose, dtype=float)


def pull_target(pose, dist):
    """目标 = 位置沿末端 x 轴水平投影后退 dist；z 与姿态原样锁死。"""
    R = quat_to_mat(pose[3:7])
    dirh = R @ np.array([1.0, 0, 0])
    dirh[2] = 0.0
    n = np.linalg.norm(dirh)
    if n < 1e-6:
        raise RuntimeError(f"{chain} 末端 x 轴接近竖直，无法定水平退向")
    dirh /= n
    t = pose.copy()
    t[0:3] = pose[0:3] - dirh * dist
    return t


def fire(motion, chain, target):
    p = Parameter()
    p.set_move_line(True)        # 笛卡尔直线
    p.set_blocking(False)        # 非阻塞→双臂可同时启动
    p.set_timeout(STEP_TIMEOUT_S)
    st = motion.set_end_effector_pose(
        target.tolist(), chain, "base_link",
        enable_collision_check=True, is_blocking=False,
        timeout=STEP_TIMEOUT_S, params=p)
    # 非阻塞模式回执语义：SUCCESS=已受理，IN_PROGRESS=已启动未到位——都算下发成功
    if st != gm.MotionStatus.SUCCESS and st != gm.MotionStatus.IN_PROGRESS:
        raise RuntimeError(f"{chain} 下发失败: {motion.status_to_string(st)}")


def converge(motion, chain, target, deadline):
    while time.monotonic() < deadline:
        cur = read_ee(motion, chain)
        err = float(np.linalg.norm(cur[0:3] - target[0:3]))
        if err <= TOL:
            return cur, err
        time.sleep(0.2)
    cur = read_ee(motion, chain)
    return cur, float(np.linalg.norm(cur[0:3] - target[0:3]))


def main():
    ap = argparse.ArgumentParser(description="双臂恒高直线回撤/推进（--push 反向原路推回）")
    ap.add_argument("--distance", type=float, default=0.10, help="总回撤距离 m（默认 0.10，分步执行）")
    ap.add_argument("--push", action="store_true",
                    help="反向：沿末端朝向原路推进（恢复退出前姿态用，同样恒高直线）")
    ap.add_argument("--step", type=float, default=STEP, help=f"每小步长度 m（默认 {STEP}）")
    ap.add_argument("--chains", default="right_arm,left_arm",
                    help="参与臂，逗号分隔（默认双臂；恢复单侧时务必只选动过的那条）")
    ap.add_argument("--dry-run", action="store_true", help="只读位姿算目标，不运动")
    ap.add_argument("--yes", action="store_true", help="跳过回车确认")
    args = ap.parse_args()
    sign = -1.0 if args.push else 1.0
    step = min(args.step, args.distance)
    chains = tuple(s.strip() for s in args.chains.split(",") if s.strip())
    bad = [c for c in chains if c not in CHAINS]
    if bad:
        print(f"✗ 未认臂名 {bad}（可选 {CHAINS}）", file=sys.stderr)
        return 2

    robot, motion = GalbotRobot(), GalbotMotion()
    try:
        if not robot.init(set()):
            print("✗ robot init 失败"); return 2
        if not motion.init():
            print("✗ motion init 失败（service_motion_plan 没跑？）"); return 2
        time.sleep(1)

        cur = {c: read_ee(motion, c) for c in chains}
        print("当前末端（base_link，[x y z qx qy qz qw]）：")
        for c in chains:
            print(f"  {c:9s} [{', '.join(f'{v:+.4f}' for v in cur[c])}]")

        if args.dry_run:
            for c in chains:
                t = pull_target(cur[c], step * sign)
                print(f"  {c} 首步目标 [{' , '.join(f'{v:+.4f}' for v in t)}]")
            print(f"dry-run：不运动（方向={'推进' if args.push else '回撤'}）。")
            return 0
        if not args.yes:
            act = "推进" if args.push else "回撤"
            input(f"\n⚠ 双臂将直线{act}各 {args.distance:.2f}m（{math.ceil(args.distance/step)} 步，"
                  "z 全程锁死）。确认槽道无遮挡、急停可及后回车…")

        done, moved = 0.0, {c: cur[c] for c in chains}
        n_steps = math.ceil(args.distance / step)
        for i in range(n_steps):
            d = min(step, args.distance - done)
            targets = {c: pull_target(moved[c], d * sign) for c in chains}
            t0 = time.monotonic()
            drift = {}
            # 实测（11-27）：规划器同一时刻只跑一条链——双臂背靠背下发时
            # 第二臂标 IN_PROGRESS 却被饿死（30s 窗口内纹丝不动）。改串行：
            # 每臂独立「下发→等到位」，恒高直线语义不变。
            for c in chains:
                fire(motion, c, targets[c])
                moved[c], err = converge(motion, c, targets[c],
                                         time.monotonic() + STEP_TIMEOUT_S)
                drift[c] = abs(moved[c][2] - cur[c][2])
            dt = time.monotonic() - t0
            done += d
            print(f"步 {i+1}/{n_steps} 退 {d:.2f}m 用时 {dt:.1f}s  "
                  f"到位残差 {[f'{c}:{float(np.linalg.norm(moved[c][0:3]-targets[c][0:3]))*1000:.0f}mm' for c in chains]}  "
                  f"z 累计漂移 {[f'{c}:{drift[c]*1000:.1f}mm' for c in chains]}")
            if max(drift.values()) > 0.02:
                print(f"⚠ z 漂移超 2cm，停止后续步（现场确认后可继续）")
                break
        print(f"\n回撤完成：累计 {done:.2f}m")
        for c in chains:
            print(f"  {c:9s} 终 [{', '.join(f'{v:+.4f}' for v in moved[c])}]  "
                  f"z 总漂移 {(moved[c][2]-cur[c][2])*1000:+.1f}mm")
        return 0
    except KeyboardInterrupt:
        print("\n已中断（规划器侧运动可能仍在收尾，观察臂停稳再靠近）", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"回撤失败：{exc}", file=sys.stderr)
        return 1
    finally:
        robot.request_shutdown()
        robot.wait_for_shutdown()
        robot.destroy()


if __name__ == "__main__":
    raise SystemExit(main())
