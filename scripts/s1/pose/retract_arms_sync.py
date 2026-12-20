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

用法（flash_pyrt311 环境）：
  python retract_arms_sync.py --dry-run                # 只规划打印，不运动
  ... retract_arms_sync.py --dir normal --probe-range  # 零运动探程：正/反朝向允许范围
  ... retract_arms_sync.py --distance 0.05             # 首次探步 5cm
  ... retract_arms_sync.py --to retract_front --tcp-speed 0.03
      # 距离自动算：读 poses.yaml 档位 FK 出目标 x 平面，退到当前末端
      # 与该平面重合（pose_prep 后的标准收尾，12-02 用户定案）
  ... retract_arms_sync.py --distance 0.08 --grip-pct 1 --grip-effort 60
      # 带件撤：全程双爪挤压（组接口，与 pose_prep ①②③ 同款）
"""
from __future__ import annotations

import argparse
import math
import sys
import time

import numpy as np
import yaml
from pathlib import Path

try:
    import galbot_sdk.s1 as gm
    from galbot_sdk.s1 import GalbotMotion, GalbotRobot, JointCommand, Trajectory, TrajectoryPoint
except ImportError:
    raise SystemExit("缺 galbot_sdk：PYTHONPATH=/data/galbot/lib 再跑")

try:                                   # 同目录公共层（解跳变二分/定自由度 IK）
    sys.path.insert(0, __file__.rsplit("/", 1)[0])
    from align_level import BISECT_DEPTH, ik_chain, ik_locked
except ImportError as e:
    raise SystemExit(f"缺同目录 align_level：{e}")

CHAINS = ("right_arm", "left_arm")
ARM_NAMES = [f"right_arm_joint{i}" for i in range(1, 8)] + \
            [f"left_arm_joint{i}" for i in range(1, 8)]
HZ = 30.0
DT = 1.0 / HZ
TCP_SPEED = 0.05        # 末端进给 m/s
JOINT_STEP_CAP = 0.05   # 相邻采样点单关节最大差 rad（防 IK 解翻转/超速）
Z_TOL = 0.0015          # 采样点 FK z 与目标线偏差容限 m
SPAN_TOL = 0.003        # 双爪距漂移守卫 m（刚体平移必须恒距，12-04 实证缺失）
POS_TOL = 0.004         # 采样点 FK 位置 vs 目标 3D 偏差容限 m
LIM_MARGIN = 0.05       # 关节距限位安全裕度 rad（饱和=爪距漂移第一根源）
LIM_TOML_DIR = "/data/galbot/config/teleop/SingoriX/real/galbot_s1-v2.0"
_LIMITS_CACHE = None


def load_limits():
    """双臂关节限位（teleop toml 权威值）：{chain: [(plb,pub)×7]}；读不到=None。"""
    global _LIMITS_CACHE
    if _LIMITS_CACHE is not None:
        return _LIMITS_CACHE
    import re
    out = {}
    for side in ("left", "right"):
        path = Path(LIM_TOML_DIR) / f"{side}_arm_pvt_ctrl.toml"
        try:
            txt = path.read_text(encoding="utf-8")
            plb = [float(x) for x in re.findall(r"limit_plb\s*=\s*(-?\d+\.?\d*)", txt)]
            pub = [float(x) for x in re.findall(r"limit_pub\s*=\s*(-?\d+\.?\d*)", txt)]
            if len(plb) >= 7 and len(pub) >= 7:
                out[f"{side}_arm"] = list(zip(plb[:7], pub[:7]))
        except Exception:
            pass
    _LIMITS_CACHE = out or None
    return _LIMITS_CACHE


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


def plan(motion, cur, dist, tcp_speed, common_dir, move_vec=None, center=False,
         span0=None, q0=None, lock_j6=False):
    """两臂直线采样 + 逐点 IK（带种子/重试/连续性/z 检查）→ 14 关节采样表。

    common_dir=True：双臂沿同一矢量运动 = 刚体平移，爪间距数学上严格
    不变（实测每臂各自朝向退会外八收缩 ~5mm/10cm）。move_vec 非空时
    直接指定 base 系运动方向（--dir right/left/forward/back 微调用）。
    center=True：--dir center 向心收拢——两臂各沿「EE→中点」水平方向
    前进 dist（张爪脱件后用，爪间距收缩 2×dist）。
    lock_j6+q0：定自由度模式——双臂 j6 钉死在 q0 当前值（冗余自由度静止
    已贴限位时防零空间漂移推过墙，12-04 用户提出），逐点走 align_level
    ik_locked 牛顿求解；⚠ 无碰撞检查，限贴面走廊内小步长平移。
    """
    n = max(2, math.ceil(dist / tcp_speed * HZ))
    dt = dist / tcp_speed / n
    if center:
        mid = (cur["right_arm"][0:3] + cur["left_arm"][0:3]) / 2.0
        dirs = {}
        for c in CHAINS:
            v = np.array([mid[0] - cur[c][0], mid[1] - cur[c][1], 0.0])
            ln = float(np.linalg.norm(v))
            if ln < 1e-6:
                raise RuntimeError(f"{c} 已在装配中点，无法向心收拢")
            dirs[c] = v / ln
    elif move_vec is not None:
        dirs = {c: move_vec for c in CHAINS}
    else:
        own = {c: pull_dir(cur[c]) for c in CHAINS}
        if common_dir:
            v = own["right_arm"] + own["left_arm"]
            v = v / np.linalg.norm(v)
            dirs = {c: v for c in CHAINS}
        else:
            dirs = own
    q_prev, tgt_prev = {}, {}
    lock_vals = {}
    if lock_j6 and q0 is not None:
        for c in CHAINS:
            q_prev[c] = np.array(q0[c], dtype=float)
            lock_vals[c] = float(q0[c][5])
    table = []
    z_err_max = 0.0
    j_step_max = 0.0
    for i in range(1, n + 1):
        s = dist * i / n
        row_sols = {}
        fk_last = {}
        for c in CHAINS:
            tgt = cur[c].copy()
            if center:
                tgt[0:3] = cur[c][0:3] + dirs[c] * s    # 向心收拢：沿 EE→中点
            elif move_vec is not None:
                tgt[0:3] = cur[c][0:3] + move_vec * s   # --dir 语义=运动矢量，直接加
            else:
                tgt[0:3] = cur[c][0:3] - dirs[c] * s    # 默认回撤：pull_dir 指向料架，取负=退出
            if c not in q_prev:
                # q0 提供 row-1 种子（无缝续接场景锚分支；seed=None 走求解器
                # 内置种子会随机翻支），lock_j6 路径已预填 q_prev 不经此
                seed = (np.array(q0[c], dtype=float)
                        if q0 is not None and c in q0 else None)
                q, err = ik_with_retry(motion, c, tgt, seed)
                if q is None:
                    raise RuntimeError(f"{c}@s={s:.3f} {err}")
                sols = [q]
            elif lock_j6 and q0 is not None:
                q, err = ik_locked(motion, c, tgt, q_prev[c], 5, lock_vals[c])
                if q is None:
                    raise RuntimeError(f"{c}@s={s:.3f} {err}")
                sols = [q]
            else:
                # 解跳变自动二分细化（12-03）：数值性翻支细分辨率下消失；
                # 真翻支（限位墙）errm 附上一点/跳变解关节值
                sols, err = ik_chain(motion, c, tgt_prev[c], q_prev[c],
                                     tgt, BISECT_DEPTH)
                if sols is None:
                    raise RuntimeError(f"{c}@s={s:.3f} {err}")
            lims = load_limits()
            for q in sols:
                if c in q_prev:
                    step = float(np.abs(q - q_prev[c]).max())
                    j_step_max = max(j_step_max, step)
                st2, fk = motion.forward_kinematics(
                    f"{c}_end_effector_mount_link", "base_link", {c: q.tolist()})
                if st2 != gm.MotionStatus.SUCCESS:
                    raise RuntimeError(f"FK 验证失败 {c}@s={s:.3f}")
                fkv = np.array(fk, dtype=float)
                # 全 3D 位置守卫（z 单轴守卫在法线/斜面模式对 x/y 漂移失明，
                # 12-04 真机实证爪距塌 500mm 级）
                pe = float(np.linalg.norm(fkv[0:3] - tgt[0:3]))
                if pe > POS_TOL:
                    raise RuntimeError(f"位置偏差 {c}@s={s:.3f}: {pe*1000:.1f}mm")
                # 关节限位裕度预检（饱和=爪距漂移第一根源）
                if lims and c in lims:
                    for j, (plb, pub) in enumerate(lims[c]):
                        if not (plb + LIM_MARGIN <= q[j] <= pub - LIM_MARGIN):
                            raise RuntimeError(
                                f"限位预检 {c}@s={s:.3f}: j{j+1}={q[j]:+.3f} "
                                f"距限位 <{LIM_MARGIN}rad（预测饱和）")
                ze = abs(float(fk[2]) - tgt[2])
                z_err_max = max(z_err_max, ze)
                if ze > Z_TOL:
                    raise RuntimeError(f"z 超差 {c}@s={s:.3f}: {ze*1000:.1f}mm > {Z_TOL*1000:.0f}mm")
                q_prev[c] = q
                fk_last[c] = fkv[0:3]
            row_sols[c] = sols
            tgt_prev[c] = tgt
        # 双爪距漂移守卫（center 模式有意收缩，豁免）
        if not center and span0 is not None:
            span_err = abs(float(np.linalg.norm(
                fk_last["left_arm"] - fk_last["right_arm"])) - span0)
            if span_err > SPAN_TOL:
                raise RuntimeError(f"爪距漂移 @s={s:.3f}: "
                                   f"{span_err*1000:.1f}mm（IK 翻支/限位饱和）")
        # 双臂本格解数可能不同：短侧末解保持补齐
        k = max(len(row_sols["right_arm"]), len(row_sols["left_arm"]))
        ra = row_sols["right_arm"] + [row_sols["right_arm"][-1]] * (k - len(row_sols["right_arm"]))
        la = row_sols["left_arm"] + [row_sols["left_arm"][-1]] * (k - len(row_sols["left_arm"]))
        for jr, jl in zip(ra, la):
            table.append(np.concatenate([jr, jl]))   # 14 关节
    return table, dt, j_step_max, z_err_max, dirs


GRIP_NAMES = ["right_gripper", "left_gripper"]


def stream_table(robot, table, dt, grip=None, feedback_cb=None):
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
        if feedback_cb is not None:
            try:
                feedback_cb(i, table[i])
            except Exception as exc:
                print(f"\n⚠ 反馈记录回调失败@i={i}：{exc}（继续下发）",
                      file=sys.stderr)
        nxt += DT
        slp = nxt - time.perf_counter()
        if slp > 0:
            time.sleep(slp)
        else:                                 # 迟到不追发，重锚节拍
            nxt = time.perf_counter()
    return 0


PROBE_TCP = 0.05         # 探程粗网格（10cm=30 点，零运动速度无意义）
PROBE_GRID = (0.01, 0.02, 0.04, 0.08, 0.16, 0.32)


def _margins_14(table, lims):
    """14 关节采样表 → 每臂（最小余量 m, 关节号 j+1）。"""
    out = {}
    for name, sl in (("right", slice(0, 7)), ("left", slice(7, 14))):
        best = (9e9, -1)
        for row in table:
            for j, (plb, pub) in enumerate(lims[name + "_arm"]):
                m = min(row[sl][j] - plb, pub - row[sl][j])
                if m < best[0]:
                    best = (m, j + 1)
        out[name] = best
    return out


def _sweep_range(motion, cur, span0, vec, margin, lims):
    """沿 vec 倍增网格试规划（零运动）→ (最远可行 m, 末点限位摘要, 失败原因)。
    首个失败档后 4 轮二分细化。margin=守卫阈值（0.05=操作口径 /
    0.008=数学口径）。"""
    global LIM_MARGIN
    last_mg, lo, hi, fail = None, 0.0, None, None
    for d in PROBE_GRID:
        LIM_MARGIN = margin
        try:
            table, _, _, _, _ = plan(motion, cur, d, PROBE_TCP, True,
                                     move_vec=vec, span0=span0)
            last_mg = _margins_14(table, lims)
            lo = d
        except Exception as e:
            hi, fail = d, str(e)
            break
    if fail is not None:
        for _ in range(4):
            mid = (lo + hi) / 2.0
            LIM_MARGIN = margin
            try:
                table, _, _, _, _ = plan(motion, cur, mid, PROBE_TCP, True,
                                         move_vec=vec, span0=span0)
                last_mg = _margins_14(table, lims)
                lo = mid
            except Exception:
                hi = mid
    return lo, last_mg, fail


def _fmt_range(clean_m, mg, fail):
    s = f"{clean_m*1000:.0f}mm"
    if mg is not None:
        s += (f"（限位关节 R j{mg['right'][1]} {mg['right'][0]*1000:.0f} / "
              f"L j{mg['left'][1]} {mg['left'][0]*1000:.0f}mrad）")
    if fail is not None:
        s += f" · 再往上 ✗ {fail[:48]}"
    return s


def probe_range(robot, motion, *, move_dir=None, own_dir=False, own_frame=False,
                normal_axis="x", grip_mount=0.0):
    """--probe-range：零运动预演当前姿态的允许平移范围。
    对所选方向的正/反两个朝向各探两档口径：操作口径（守卫 50mrad，
    真机可直接跑的距离）与数学口径（守卫 8mrad，IK 理论墙）。"""
    if move_dir == "center":
        print("✗ --dir center 是向心收拢，范围语义不同，不支持探程",
              file=sys.stderr)
        return 3
    lims = load_limits()
    cur = {c: read_ee(motion, c) for c in CHAINS}
    span0 = float(np.linalg.norm(cur["left_arm"][0:3] - cur["right_arm"][0:3]))
    move_vec = None
    if move_dir == "normal":
        axes = {}
        for c in CHAINS:
            qn = cur[c][3:7] / np.linalg.norm(cur[c][3:7])
            col = quat_to_mat(qn)[:, {"x": 0, "y": 1, "z": 2}[normal_axis]]
            if grip_mount and normal_axis == "x":
                zcol = quat_to_mat(qn)[:, 2]
                col = (col * math.cos(math.radians(grip_mount))
                       - zcol * math.sin(math.radians(grip_mount)))
                col = col / np.linalg.norm(col)
            axes[c] = col
        v = axes["right_arm"] + axes["left_arm"]
        if float(np.linalg.norm(v)) < 1e-6:
            print("✗ 两臂法线轴反向相消，无法取均值", file=sys.stderr)
            return 3
        move_vec = v / np.linalg.norm(v)
        elev = math.degrees(math.asin(max(-1.0, min(1.0, float(move_vec[2])))))
        azim = math.degrees(math.atan2(float(move_vec[1]), float(move_vec[0])))
        print(f"[normal] 法线方位 {azim:+.2f}° 仰角 {elev:+.2f}° → 坡度 "
              f"{abs(90.0 - abs(elev)):.1f}°")
    elif move_dir:
        move_vec = {"back":    np.array([-1.0, 0.0, 0.0]),
                    "forward": np.array([1.0, 0.0, 0.0]),
                    "left":    np.array([0.0, 1.0, 0.0]),
                    "right":   np.array([0.0, -1.0, 0.0])}[move_dir]
        if own_frame:
            ownp = {c: pull_dir(cur[c]) for c in CHAINS}
            vv = ownp["right_arm"] + ownp["left_arm"]
            psi = math.atan2(float(vv[1]), float(vv[0]))
            ca, sa = math.cos(psi), math.sin(psi)
            move_vec = np.array([move_vec[0] * ca - move_vec[1] * sa,
                                 move_vec[0] * sa + move_vec[1] * ca, 0.0])
    else:
        own = {c: pull_dir(cur[c]) for c in CHAINS}
        v = own["right_arm"] + own["left_arm"]
        move_vec = v / np.linalg.norm(v)        # run() 回撤方向 = −pull 均值
    if move_dir == "normal":
        labels = (("外撤（−n̂）", -move_vec), ("压入（+n̂）", move_vec))
    elif move_dir:
        labels = ((f"--dir {move_dir}" + ("（own-frame）" if own_frame else ""),
                   move_vec), ("反向", -move_vec))
    else:
        # 无 --dir：run() 回撤 = 沿 −pull 均值；此处 move_vec=+pull 均值
        labels = (("回撤（−pull 均值）", -move_vec), ("反向（+pull 朝料架）", move_vec))
    print(f"当前末端 x：右 {cur['right_arm'][0]:+.3f} 左 {cur['left_arm'][0]:+.3f}"
          f"  span {span0*1000:.0f}mm")
    for tag, vec in labels:
        clean, mg, clean_fail = _sweep_range(motion, cur, span0, vec, 0.05, lims)
        wall, _, wall_fail = _sweep_range(motion, cur, span0, vec, 0.008, lims)
        vec_s = f"[{', '.join(f'{x:+.2f}' for x in vec)}]"
        print(f"  {tag} {vec_s}")
        cs = ("≥" if clean_fail is None else "") + f"{clean*1000:.0f}mm"
        if mg is not None:
            cs += (f"（限位关节 R j{mg['right'][1]} {mg['right'][0]*1000:.0f} / "
                   f"L j{mg['left'][1]} {mg['left'][0]*1000:.0f}mrad）")
        if clean_fail is not None:
            cs += f" · 再往上 ✗ {clean_fail[:56]}"
        print(f"    守卫内干净（50mrad）: {cs}")
        ws = ("≥" if wall_fail is None else "") + f"{wall*1000:.0f}mm"
        if wall_fail is not None:
            ws += f" · 再往上 ✗ {wall_fail[:56]}"
        print(f"    数学上限（8mrad）  : {ws}")
    print("（零运动，未下发任何指令）")
    return 0


def run(robot, motion, *, distance=None, tcp_speed=TCP_SPEED, own_dir=False,
        move_dir=None, own_frame=False, to_pose=None, to_x=None, grip=None,
        center_target=None, normal_axis="x", lock_j6=False, grip_mount=0.0,
        slope_assumed=None, azim_assumed=None, lim_margin=None,
        yes=False, dry_run=False, settle=True):
    """单阶段执行（pose_prep 链式调用入口）：不 init/shutdown，调用方管理生命周期。
    to_pose=poses.yaml 档位名：距离自动算——档位关节 FK 出目标 x 平面，回撤到
    两末端所在 x 与目标平面重合（pose_prep 后的标准收尾，12-02 用户定案）。
    to_x=base 系绝对 x 平面 m：同 to_pose 机制但目标直接给数（配 --dir back
    =「退到身前固定位置」，与起点无关，12-18 用户提）。
    grip=(width, speed, effort) 时运动全程双爪挤压防滑。
    lock_j6=True：定自由度模式，双臂 j6 钉死当前值求解（贴限位姿态防漂移）。
    grip_mount：新爪安装角 deg（绕法兰 y 的物理前向偏转，12-10 实测 20.5）——
    normal 模式的法线估计用物理前向（法兰x·cosδ − 法兰z·sinδ）代替裸法兰 x；
    0=旧爪行为。仅影响 normal_axis='x' 路径。
    slope_assumed：normal 模式回退法线仰角按此坡度假设取（90−slope），方位角
    沿用现测（12-11：贴平前现测仰角偏浅 55.5°，按 27° 假设抬到 63° 让件底
    让开承重台；相对真销轴仅偏 ~1.5°）；None=用现测爪朝向。
    azim_assumed：normal 方位角假设 deg（回撤先行时爪还没对齐、朝向不可靠——
    12-11 复位态实测偏 −5.2°，直接假设料架方位 0；None=沿用现测）。"""
    global LIM_MARGIN
    if lim_margin is not None:
        LIM_MARGIN = lim_margin   # 本次调用覆盖保护带（贴边构型收拢用小余量）
    try:
        time.sleep(1.0 if settle else 0.2)

        cur = {c: read_ee(motion, c) for c in CHAINS}
        print("当前末端（base_link）：")
        for c in CHAINS:
            print(f"  {c:9s} pos [{', '.join(f'{v:+.4f}' for v in cur[c][0:3])}]")

        t0 = time.monotonic()
        move_vec = None
        center = move_dir == "center"
        normal = move_dir == "normal"
        if normal:
            # 法线模式：双爪贴合斜面时，两臂法兰前向轴（x 轴）均值 ≈ 斜面
            # 法线——沿 ±n̂ 刚体平移（--distance 正=沿 n̂，负=反向）。z 随
            # 目标 3D 走（不锁水平面），面内漂移由逐点 IK 目标+FK 守卫约束。
            if own_frame:
                print("✗ --dir normal 与 --own-frame 不兼容（法线本身是 3D）",
                      file=sys.stderr)
                return 3
            axis_idx = {"x": 0, "y": 1, "z": 2}[normal_axis]
            axes = {}
            for c in CHAINS:
                qn = cur[c][3:7] / np.linalg.norm(cur[c][3:7])
                col = quat_to_mat(qn)[:, axis_idx]
                if grip_mount and axis_idx == 0:
                    # 新爪安装角修正（12-10 实测 δ=20.5）：物理前向 =
                    # 法兰x·cosδ − 法兰z·sinδ（同向安装均值不抵消 δ，
                    # 实证坡度读数 54.6°→修正后应回落 ~30°）
                    zcol = quat_to_mat(qn)[:, 2]
                    col = (col * math.cos(math.radians(grip_mount))
                           - zcol * math.sin(math.radians(grip_mount)))
                    col = col / np.linalg.norm(col)
                axes[c] = col
            v = axes["right_arm"] + axes["left_arm"]
            ln = float(np.linalg.norm(v))
            if ln < 1e-6:
                print("✗ 两臂法线轴反向相消，无法取均值", file=sys.stderr)
                return 3
            n_hat = v / ln
            dev = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(
                axes["right_arm"] / np.linalg.norm(axes["right_arm"]),
                axes["left_arm"] / np.linalg.norm(axes["left_arm"])))))))
            if dev > 15.0:
                print(f"⚠ 两臂法线轴夹角 {dev:.1f}°>15°（爪没贴平斜面？），"
                      "以均值继续", file=sys.stderr)
            elev = math.degrees(math.asin(max(-1.0, min(1.0, float(n_hat[2])))))
            azim = math.degrees(math.atan2(float(n_hat[1]), float(n_hat[0])))
            print(f"[normal] 法线（{normal_axis} 轴均值）方位角 {azim:+.2f}° "
                  f"仰角 {elev:+.2f}° → 斜面与水平面夹角 "
                  f"{abs(90.0 - abs(elev)):.2f}°", flush=True)
            if slope_assumed is not None or azim_assumed is not None:
                # 回退法线按假设取（仰角=90−坡度假设；方位角可假设）：
                # 对齐/贴平前爪朝向不可靠（12-11 真机仰角偏浅 6°、复位态
                # 方位角偏 5°），回撤先行时方向必须与爪状态解耦
                az_e = azim if azim_assumed is None else float(azim_assumed)
                el_e = (elev if slope_assumed is None
                        else slope_assumed - 90.0)        # into-slope 同号
                ea = math.radians(el_e)
                n_hat = np.array(
                    [math.cos(ea) * math.cos(math.radians(az_e)),
                     math.cos(ea) * math.sin(math.radians(az_e)),
                     math.sin(ea)])
                tag = "[dir-assumed]" if azim_assumed is not None else "[slope-assumed]"
                print(f"{tag} 回退法线按假设取：仰角 {elev:+.2f}° → {el_e:+.2f}°，"
                      f"方位角 {azim:+.2f}° → {az_e:+.2f}°", flush=True)
            move_vec = n_hat                       # 折叠符号见 dist 赋值处
        if move_dir and not center and not normal:
            move_vec = {"back":    np.array([-1.0, 0.0, 0.0]),
                        "forward": np.array([1.0, 0.0, 0.0]),
                        "left":    np.array([0.0, 1.0, 0.0]),
                        "right":   np.array([0.0, -1.0, 0.0])}[move_dir]
            if own_frame:
                # --dir 方向随组件当前朝向转（转身后横移/后退跟随新姿态）：
                # 方位角 ψ=两臂法兰 x 均值方向，move_vec 绕 z 转 ψ
                ownp = {c: pull_dir(cur[c]) for c in CHAINS}
                v = ownp["right_arm"] + ownp["left_arm"]
                psi = math.atan2(float(v[1]), float(v[0]))
                ca, sa = math.cos(psi), math.sin(psi)
                move_vec = np.array([move_vec[0] * ca - move_vec[1] * sa,
                                     move_vec[0] * sa + move_vec[1] * ca, 0.0])

        # 方向矢量（与 plan() 内部同构，提前算——--to 需要 dirs 折算平面距离）
        if center:
            dirs = None                            # plan() 内按 EE→中点现算
        elif move_vec is not None:
            dirs = {c: move_vec for c in CHAINS}
        else:
            own = {c: pull_dir(cur[c]) for c in CHAINS}
            if not own_dir:
                v = own["right_arm"] + own["left_arm"]
                v = v / np.linalg.norm(v)
                dirs = {c: v for c in CHAINS}
            else:
                dirs = own
        dist = distance
        if normal and dist is not None and dist < 0:
            move_vec = -move_vec                   # 负距离=沿法线反向
            dist = -dist
        if center:
            span_now = float(np.linalg.norm(
                cur["left_arm"][0:3] - cur["right_arm"][0:3]))
            if center_target is not None:
                # 目标半距语义（安全）：收拢到每爪距中点 center_target 为止，
                # 已在目标内（爪距更近）则不动——固定行程在近距构型会碰撞
                dist = max(0.0, span_now / 2.0 - float(center_target))
                print(f"[center] 当前爪距 {span_now*1000:.0f}mm → 目标半距 "
                      f"{center_target*1000:.0f}mm（终态爪距 "
                      f"{2*center_target*1000:.0f}mm）→ 每侧收拢 {dist*1000:.1f}mm",
                      flush=True)
                if dist <= 0.005:
                    print("已在目标内（每侧差 ≤5mm），无需收拢。")
                    return 0
            else:
                if span_now < 2.0 * dist + 0.05:
                    print(f"✗ 当前爪距 {span_now*1000:.0f}mm 不足以向心收拢 "
                          f"2×{dist*1000:.0f}mm（两侧各留 ≥25mm）", file=sys.stderr)
                    return 3

        sx = None
        if to_x is not None and to_pose is not None:
            print("✗ --to 与 --to-x 互斥", file=sys.stderr)
            return 3
        if to_x is not None or to_pose is not None:
            if dist is not None:
                print("✗ --to/--to-x 与 --distance 互斥", file=sys.stderr)
                return 3
            if center:
                print("✗ --to/--to-x 与 --dir center 不兼容", file=sys.stderr)
                return 3
            if to_x is not None:
                sx = {"right_arm": to_x, "left_arm": to_x}
            else:
                doc = yaml.safe_load(
                    (Path(__file__).resolve().parent / "poses.yaml")
                    .read_text(encoding="utf-8"))
                pose = (doc.get("poses") or {}).get(to_pose)
                marker = (doc.get("markers") or {}).get(to_pose)
                if pose and all(c in pose for c in CHAINS):
                    sx = {}
                    for c in CHAINS:
                        st2, fk = motion.forward_kinematics(
                            f"{c}_end_effector_mount_link", "base_link",
                            {c: [float(v) for v in pose[c]]})
                        if st2 != gm.MotionStatus.SUCCESS:
                            print(f"✗ 档位 {to_pose} FK 失败 {c}",
                                  file=sys.stderr)
                            return 3
                        sx[c] = float(np.array(fk, dtype=float)[0])
                elif isinstance(marker, (int, float)):
                    # markers 标记：数值=base 系绝对 x 平面 m（如 tuck_front_x）
                    sx = {"right_arm": float(marker),
                          "left_arm": float(marker)}
                else:
                    print(f"✗ 档位/标记 {to_pose} 不存在（poses 需双臂关节，"
                          "markers 需数值）", file=sys.stderr)
                    return 3
            if abs(float(np.mean([dirs[c][0] for c in CHAINS]))) < 0.5:
                print("✗ 运动方向 x 分量过小，按 x 平面定位无意义", file=sys.stderr)
                return 3
            # 距离折算按 plan() 的符号约定：move_vec 模式 tgt=cur+vec*s，
            # 默认回撤模式 tgt=cur−dirs*s（dirs=pull 朝向=指向料架）
            if move_vec is not None:
                need = {c: (sx[c] - cur[c][0]) / dirs[c][0] for c in CHAINS}
            else:
                need = {c: (cur[c][0] - sx[c]) / dirs[c][0] for c in CHAINS}
            dist = float(np.mean(list(need.values())))
            spread = abs(need["right_arm"] - need["left_arm"])
            plane = f"--to-x {to_x:+.4f}" if to_x is not None \
                else f"档位/标记 {to_pose}"
            print(f"目标平面 x（{plane}）：右 {sx['right_arm']:+.4f} / "
                  f"左 {sx['left_arm']:+.4f}  当前 x：右 {cur['right_arm'][0]:+.4f} / "
                  f"左 {cur['left_arm'][0]:+.4f}")
            print(f"→ 计算回撤 {dist*1000:.1f} mm（两臂所需差 {spread*1000:.1f} mm，"
                  "取均值刚体平移）")
            if spread > 0.01:
                print("⚠ 两臂所需距离差 >1cm（起点与档位姿态差得远？），以均值落平面")
            if dist <= 0.005:
                print("已在该平面（≤5mm），无需后退。")
                return 0

        span0 = float(np.linalg.norm(
            cur["left_arm"][0:3] - cur["right_arm"][0:3]))
        q0 = None
        if lock_j6:
            q0 = {}
            for c in CHAINS:
                names = [f"{c}_joint{i}" for i in range(1, 8)]
                q0[c] = np.array(robot.get_joint_positions(joint_names=names),
                                 dtype=float)
            print(f"[lock-j6] 双臂 j6 钉死：右 {q0['right_arm'][5]:+.3f} / "
                  f"左 {q0['left_arm'][5]:+.3f}（定自由度求解，无碰撞检查）")
        table, dt, j_step_max, z_err_max, dirs = plan(
            motion, cur, dist, tcp_speed,
            common_dir=not own_dir, move_vec=move_vec, center=center,
            span0=span0, q0=q0, lock_j6=lock_j6)
        n = len(table)
        print(f"\n规划完成（{time.monotonic()-t0:.1f}s，零运动）：")
        if center:
            mode = f"--dir center（向中心收拢，每侧 {dist*1000:.0f}mm，爪距收 2×）"
        elif normal:
            mode = f"--dir normal（沿斜面法线 {dist*1000:.0f}mm）"
        else:
            mode = (f"--dir {move_dir}" + ("（随件朝向）" if own_frame else "")
                    if move_vec is not None else
                    ("公共方向(爪距不变)" if not own_dir else "各自朝向"))
        if to_x is not None:
            mode += f" → x={to_x:+.3f} 平面"
        elif to_pose is not None:
            mode += f" → {to_pose} 平面"
        mv = dirs["right_arm"]
        mv_txt = (f"[{mv[0]:+.3f}, {mv[1]:+.3f}, {mv[2]:+.3f}]" if normal
                  else f"[{mv[0]:+.3f}, {mv[1]:+.3f}]")
        print(f"  模式={mode}  运动矢量 {mv_txt}")
        print(f"  采样 {n} 点 @ {HZ:.0f}Hz  时长 {n*DT:.1f}s  "
              f"关节步峰值 {j_step_max*1000:.1f}mrad  z 误差峰值 {z_err_max*1000:.2f}mm"
              + (f"  爪挤压 width={grip[0]*1000:.1f}mm effort={grip[2]:.0f}" if grip else ""))
        if dry_run:
            print("dry-run：不运动。")
            return 0
        if not yes:
            act = (f"双臂将向中心各收拢 {dist*1000:.0f}mm（须已张爪脱件）"
                   if center else f"双臂将同步直线回撤 {dist:.2f}m")
            input(f"\n⚠ {act} / {n*DT:.1f}s。"
                  "确认退出槽道无遮挡、急停可及后回车…")

        print("\n下发中…")
        rc = stream_table(robot, table, dt, grip=grip)

        time.sleep(0.5 if settle else 0.25)       # 末点走完
        if rc:
            return rc
        fin = {c: read_ee(motion, c) for c in CHAINS}
        span_fin = float(np.linalg.norm(
            fin["left_arm"][0:3] - fin["right_arm"][0:3]))
        dspan = (span_fin - span0) * 1000
        print("\n完成。末端终位：")
        ok = True
        for c in CHAINS:
            dz = (fin[c][2] - cur[c][2]) * 1000
            ex = (f"  距目标平面 {(fin[c][0]-sx[c])*1000:+.1f} mm"
                  if sx is not None else "")
            print(f"  {c:9s} pos [{', '.join(f'{v:+.4f}' for v in fin[c][0:3])}]  "
                  f"z 总漂移 {dz:+.2f}mm{ex}")
            # normal 模式 z 有意随斜面走，不设水平 z 判据
            if not normal and abs(dz) > 5.0:
                ok = False
            if sx is not None and abs(fin[c][0] - sx[c]) > 0.01:
                ok = False
        # 爪距守卫：刚体平移全程恒距（normal 模式同样适用）
        if abs(dspan) > 5.0:
            ok = False
        tag = ("z 高度保持" + ("；平面落位" if sx is not None else "") +
               f"；爪距 {span0*1000:.1f}→{span_fin*1000:.1f}mm（Δ{dspan:+.2f}）" +
               (" 合格 ✓" if ok else " ⚠ 超差，检查"))
        print(tag)
        return 0
    except KeyboardInterrupt:
        print("\n已中断（停发即停，轨迹走完当前拍即静止）", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"同步回撤失败：{exc}", file=sys.stderr)
        return 1


def main():
    global LIM_MARGIN
    ap = argparse.ArgumentParser(description="双臂真·同步恒高直线回撤（共享时间轴单流）")
    ap.add_argument("--distance", type=float, default=None,
                    help="总回撤距离 m（默认 0.10；与 --to 互斥）")
    ap.add_argument("--to", default=None, metavar="POSE",
                    help="回撤到 poses.yaml 档位 FK 的 x 平面（推荐 retract_front），"
                         "或 markers 数值标记的绝对 x 平面（如 tuck_front_x）——"
                         "距离自动计算")
    ap.add_argument("--to-x", type=float, default=None, metavar="X_M",
                    help="回撤到 base 系绝对 x 平面 m（配 --dir back=退到身前"
                         "固定位置，与起点无关；与 --to/--distance 互斥）")
    ap.add_argument("--tcp-speed", type=float, default=TCP_SPEED, help=f"末端进给 m/s（默认 {TCP_SPEED}）")
    ap.add_argument("--own-dir", action="store_true",
                    help="各臂沿自身朝向退（默认=公共方向刚体平移，爪间距严格不变）")
    ap.add_argument("--dir", choices=["back", "forward", "left", "right", "center",
                                      "normal"],
                    help="base 系运动方向（微调用；back=后退, right=−y, left=+y）。"
                         "指定后双臂沿该轴刚体平移，优先于 --own-dir；"
                         "center=向心收拢（张爪脱件用，配 --center-target）；"
                         "normal=沿斜面法线刚体平移（法线=两爪前向轴均值，"
                         "--distance 正=沿法线负=反向，z 随动不锁水平）")
    ap.add_argument("--normal-axis", choices=["x", "y", "z"], default="x",
                    help="normal 模式取哪条法兰轴当斜面法线（默认 x=前向轴）")
    ap.add_argument("--center-target", type=float, default=0.20,
                    help="center 模式目标半距：每爪距装配中点 X m（默认 0.20="
                         "终态爪距 40cm，用户定案）；已更近则不动（防碰撞）")
    ap.add_argument("--own-frame", action="store_true",
                    help="--dir 方向按组件当前朝向解释（随 sync_turn 转身旋转；"
                         "默认=base 系固定方向不随转）")
    ap.add_argument("--grip-pct", type=float, default=None,
                    help="带件撤：全程双爪挤压行程百分比 0-100（如 1；优先于 --grip-width）")
    ap.add_argument("--grip-width", type=float, default=None, help="同 --grip-pct 但绝对宽度 m")
    ap.add_argument("--grip-speed", type=float, default=0.15, help="爪速度帽 m/s")
    ap.add_argument("--grip-effort", type=float, default=60.0, help="爪夹持力上限 N·m（上限 100）")
    ap.add_argument("--dry-run", action="store_true", help="只规划打印，不运动")
    ap.add_argument("--yes", action="store_true", help="跳过回车确认")
    ap.add_argument("--lim-margin", type=float, default=LIM_MARGIN,
                    help="关节距限位安全裕度 rad（默认 0.05；贴墙姿态探边测试可放低）")
    ap.add_argument("--lock-j6", action="store_true",
                    help="定自由度求解：双臂 j6 钉死当前值（冗余自由度贴限位时"
                         "防零空间漂移推过墙；⚠ 无碰撞检查，限走廊内小步长平移）")
    ap.add_argument("--probe-range", action="store_true",
                    help="零运动探程：对当前方向正/反两个朝向各报"
                         "「守卫内干净距离（50mrad）/数学上限（8mrad）」"
                         "（--dir normal = 外撤/压入；--distance 被忽略）")
    ap.add_argument("--grip-mount", type=float, default=20.5,
                    help="新爪安装角 deg（绕法兰 y 的物理前向偏转，12-10 实测"
                         "20.5；normal 模式法线估计自动修正；0=旧爪行为）")
    ap.add_argument("--slope-assumed", type=float, default=None,
                    help="normal 回退法线仰角按此坡度假设取（90−slope，方位角"
                         "沿用现测；贴平前现测偏浅时用它抬仰让件底让台；缺省="
                         "用现测爪朝向）")
    ap.add_argument("--azim-assumed", type=float, default=None,
                    help="normal 回退法线方位角假设 deg（回撤先行时爪未对齐、"
                         "朝向不可靠，直接假设料架方位；缺省=用现测）")
    args = ap.parse_args()
    LIM_MARGIN = args.lim_margin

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
        if args.probe_range:
            if args.to or args.to_x is not None:
                print("✗ --probe-range 与 --to/--to-x 不兼容", file=sys.stderr)
                return 3
            return probe_range(robot, motion, move_dir=args.dir,
                               own_dir=args.own_dir, own_frame=args.own_frame,
                               normal_axis=args.normal_axis,
                               grip_mount=args.grip_mount)
        return run(robot, motion, distance=args.distance, tcp_speed=args.tcp_speed,
                   own_dir=args.own_dir, move_dir=args.dir, own_frame=args.own_frame,
                   center_target=args.center_target, normal_axis=args.normal_axis,
                   lock_j6=args.lock_j6, grip_mount=args.grip_mount,
                   slope_assumed=args.slope_assumed, azim_assumed=args.azim_assumed,
                   to_pose=args.to, to_x=args.to_x,
                   grip=grip, yes=args.yes, dry_run=args.dry_run)
    finally:
        robot.request_shutdown()
        robot.wait_for_shutdown()
        robot.destroy()


if __name__ == "__main__":
    raise SystemExit(main())
