"""右臂关节+末端位姿只读探针（零运动，2026-11-27）。

读三路，全程无任何 set_* 指令：
  1. 右臂 7 关节 get_joint_positions（指令系，与下发/限位同系）
  2. 同名 get_joint_states（反馈系：返回序=规范序须按 joint_name 对号；
     current=力矩代理。⚠ 10-29 曾实测 position 与指令系符号相反，
     11-27 复测两系相等——镜像口径已过时或机体重新标定过，见记忆）
  3. 末端位姿：
     a. GalbotMotion FK（get_end_effector_pose_on_chain / forward_kinematics，
        依赖 service_motion_plan 在跑，没跑则 init False）
     b. 离线兜底：numpy 手搓 s1_twin_ready.urdf 链式 FK（torso+右臂，
        base_link 系，与 SDK 同参考系；pose=[x,y,z,qx,qy,qz,qw]）

夹爪 get_gripper_state（11-02 起末端卸载过，读数如实打印）。

用法（真机只读）：
  PYTHONPATH=/data/galbot/lib ~/miniforge3/envs/flash_pyrt311/bin/python \
      right_arm_pose_probe.py
"""
from __future__ import annotations

import math
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

try:
    import galbot_sdk.s1 as gm
    from galbot_sdk.s1 import GalbotMotion, GalbotRobot
except ImportError:
    raise SystemExit("缺 galbot_sdk：PYTHONPATH=/data/galbot/lib 再跑")

RIGHT_ARM = [f"right_arm_joint{i}" for i in range(1, 8)]
RIGHT_LINK = "right_arm_end_effector_mount_link"
REF = "base_link"
TWIN_URDF = Path(__file__).resolve().parents[1] / "s1_body_control" / "s1_twin_ready.urdf"


def rpy_to_mat(r, p, y):
    cr, sr, cp, sp, cy, sy = (math.cos(r), math.sin(r), math.cos(p),
                              math.sin(p), math.cos(y), math.sin(y))
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def axis_angle_to_mat(axis, q):
    a = np.asarray(axis, dtype=float)
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(q) * K + (1 - math.cos(q)) * (K @ K)


def mat_to_quat(R):
    """旋转矩阵 → [x,y,z,w]（SDK 同约定）。"""
    t = R.trace()
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        w, x, y, z = 0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] >= R[1, 1] and R[0, 0] >= R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w, x, y, z = (R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] >= R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w, x, y, z = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w, x, y, z = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s
    q = np.array([x, y, z, w])
    return q / np.linalg.norm(q)


def urdf_fk(q_by_joint, target_link=RIGHT_LINK, urdf_path=TWIN_URDF):
    """URDF 链式 FK：target_link 相对 base_link 的 [x,y,z,qx,qy,qz,qw]。"""
    root = ET.parse(urdf_path).getroot()
    joints = {}
    child_of = {}
    for j in root.findall("joint"):
        ty = j.get("type")
        origin = j.find("origin")
        xyz = np.array([float(v) for v in (origin.get("xyz", "0 0 0")).split()]) if origin is not None else np.zeros(3)
        rpy = [float(v) for v in (origin.get("rpy", "0 0 0")).split()] if origin is not None else [0.0, 0.0, 0.0]
        ax = j.find("axis")
        axis = [float(v) for v in ax.get("xyz").split()] if ax is not None else [0.0, 0.0, 1.0]
        joints[j.get("name")] = dict(type=ty, xyz=xyz, rpy=rpy, axis=axis)
        child_of[j.find("child").get("link")] = j.get("name")

    chain = []
    link = target_link
    jparent = {j.get("name"): j.find("parent").get("link") for j in root.findall("joint")}
    while link in child_of:
        jn = child_of[link]
        chain.append(jn)
        link = jparent[jn]
    chain.reverse()

    T = np.eye(4)
    for jn in chain:
        jd = joints[jn]
        Tj = np.eye(4)
        Tj[:3, :3] = rpy_to_mat(*jd["rpy"])
        Tj[:3, 3] = jd["xyz"]
        q = q_by_joint.get(jn)
        Td = np.eye(4)
        if jd["type"] in ("revolute", "continuous") and q is not None:
            Td[:3, :3] = axis_angle_to_mat(jd["axis"], q)
        elif jd["type"] == "prismatic" and q is not None:
            a = np.asarray(jd["axis"], dtype=float)
            Td[:3, 3] = a / np.linalg.norm(a) * q
        T = T @ Tj @ Td
    return np.round(T[:3, 3], 5), mat_to_quat(T[:3, :3])


def main():
    robot = GalbotRobot()
    motion = GalbotMotion()
    try:
        if not robot.init(set()):
            print("✗ robot init 失败")
            return 2
        print("✓ robot init 成功（enabled=∅，纯读面）")
        time.sleep(2)

        # ── 1. 关节角（指令系）──
        pos = robot.get_joint_positions(joint_names=RIGHT_ARM)
        torso = robot.get_joint_positions(joint_names=["torso_lift_joint1"])
        print("\n== 右臂关节角（get_joint_positions，指令系 rad）==")
        for n, v in zip(RIGHT_ARM, pos):
            print(f"  {n:18s} {v:+.4f}")
        print(f"  {'torso_lift_joint1':18s} {torso[0]:+.4f}  (m, 升降高度)")

        # ── 2. 实时状态（反馈系，按名对号）──
        states = robot.get_joint_states(joint_names=RIGHT_ARM)
        by_name = {s.joint_name: s for s in states}
        print("\n== 右臂关节状态（get_joint_states，反馈系；"
              "position 与指令系符号相反，勿直接比较）==")
        missing = [n for n in RIGHT_ARM if n not in by_name]
        if missing:
            print(f"  ⚠ 缺名 {missing}，宁停勿采错标")
        for n in RIGHT_ARM:
            s = by_name.get(n)
            if s is None:
                continue
            print(f"  {n:18s} pos={s.position:+.4f}  vel={s.velocity:+.4f}  "
                  f"cur={s.current:+.3f}  eff={s.effort:.3f}")

        # ── 3. 夹爪 ──
        try:
            g = robot.get_gripper_state("right_gripper")
            print(f"\n== 右夹爪 ==\n  width={g.width:.4f} m  "
                  f"vel={g.velocity:.4f}  eff={g.effort:.3f}  "
                  f"is_moving={g.is_moving}")
        except Exception as e:
            print(f"\n== 右夹爪 == 读取异常：{e}")

        # ── 4a. 离线 FK（numpy + 孪生 URDF，零服务依赖）──
        print(f"\n== 末端位姿（离线 FK：{TWIN_URDF.name}，base_link 系，[x,y,z,qx,qy,qz,qw]）==")
        try:
            qmap = dict(zip(RIGHT_ARM, pos))
            qmap["torso_lift_joint1"] = torso[0]
            p_om, q_om = urdf_fk(qmap)
            print(f"  pos = [{', '.join(f'{v:+.4f}' for v in p_om)}]  m")
            print(f"  quat = [{', '.join(f'{v:+.5f}' for v in q_om)}]  (xyzw)")
        except Exception as e:
            print(f"  ✗ 离线 FK 异常：{e}")

        # ── 4b. GalbotMotion FK（服务在跑才有；作交叉验证）──
        print("\n== GalbotMotion FK（service_motion_plan 在跑才有）==")
        if not motion.init():
            print("  ✗ motion init 失败（规划服务未跑），离线 FK 即最终结果")
            return 0
        time.sleep(1)

        st, pose = motion.get_end_effector_pose_on_chain("right_arm", "EndEffector", REF)
        if st == gm.MotionStatus.SUCCESS:
            print(f"  on_chain EndEffector : [{', '.join(f'{v:+.5f}' for v in pose)}]")
            try:
                d = max(abs(a - b) for a, b in zip(p_om[:3], pose[:3]))
                print(f"  与离线 FK 位置互差 max = {d*1000:.1f} mm "
                      f"({'一致 ✓' if d < 0.02 else '⚠ 不一致，须排查'})")
            except NameError:
                pass
        else:
            print(f"  on_chain 失败: {motion.status_to_string(st)}")
        return 0
    finally:
        robot.request_shutdown()
        robot.wait_for_shutdown()
        robot.destroy()


if __name__ == "__main__":
    raise SystemExit(main())
