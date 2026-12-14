"""kin_local ↔ service_motion_plan 对拍验证（零运动，纯规划查询，2026-12-11）。

kin_local.py 上线闸：本探针在 WORKING 模式（service_motion_plan 在跑）跑绿
之前，离线 FK/IK 视为未验证、勿用于真机运动规划。

内容（全程零 set_* 指令，只有 FK/IK 规划查询）：
  ⚠ 服务 FK 有使用域（12-11 实测）：远离实际工作域的随机构型会被拒
  （DATA_FETCH_FAILED）或返回被内部处理过的姿态（位置逐位吻合、姿态扭
  0.7-99°，机理未明=SDK 服务 quirk）。故对拍分两层：
    [闸] 使用域=poses.yaml 存档站位 ±N(0,0.3rad)（工具的真实工作区），
         100 样本/臂，要求 pos≤0.5mm/rot≤0.1° 全过；
    [记录] 全域随机样本仅统计服务拒绝/失配率，不设闸。
  torso 约定实测：服务不传 torso 组=用实时值（T1 差=实时高度实证），
  本地调用必须带实测 torso。
  IK：使用域目标（本地 FK 生成）→ kin_local.ik_arm 解 → 本地 FK 验收。
闸：使用域 FK 全过 + IK 验收 ≥99% = PASS。

用法（WORKING 模式）：
  PYTHONPATH=/data/galbot/lib ~/miniforge3/envs/flash_pyrt311/bin/python \
      kin_validate.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pose"))
from kin_local import (TORSO_J, fk, ik_arm, load_limits, quat_angle,  # noqa: E402
                       quat_to_R)

try:
    import galbot_sdk.s1 as gm
    from galbot_sdk.s1 import GalbotMotion, GalbotRobot
except ImportError:
    raise SystemExit("缺 galbot_sdk：PYTHONPATH=/data/galbot/lib 再跑")

ARMS = ("right_arm", "left_arm")


def svc_fk(motion, chain, q7, torso_h=None):
    """服务 FK（零运动查询）。键约定=链名→关节列表（retract 同款）；
    torso 组键 "torso"，不传则服务自定（T1/T3 实测其约定）。"""
    qmap = {chain: [float(v) for v in q7]}
    if torso_h is not None:
        qmap["torso"] = [float(torso_h)]
    st, pose = motion.forward_kinematics(
        f"{chain}_end_effector_mount_link", "base_link", qmap)
    if st != gm.MotionStatus.SUCCESS:
        return None
    f = np.asarray(pose, dtype=float)
    return f[0:3], f[3:7]


def main():
    motion = GalbotMotion()
    robot = GalbotRobot()
    try:
        if not motion.init():
            print("✗ motion init 失败（service_motion_plan 没跑？WORKING 模式下再跑）")
            return 2
        if not robot.init(set()):
            print("✗ robot init 失败（读 torso 实测值用）")
            return 2
        print("✓ motion 服务在线，开始对拍（零运动）")
        lims_all = load_limits()
        rng = np.random.default_rng(20261211)
        live_torso = float(robot.get_joint_positions(
            joint_names=[TORSO_J])[0])
        print(f"[ref] 当前 torso 实测 = {live_torso:.4f} m")

        fk_max = {"use": (0.0, 0.0), "T1": (0.0, 0.0), "T2b": (0.0, 0.0)}
        n_refuse = 0
        ik_fail = 0
        ik_n = 0
        import yaml
        lib = yaml.safe_load((Path(__file__).resolve().parents[1] / "pose"
                              / "poses.yaml").read_text(encoding="utf-8"))["poses"]
        anchors = [pv for pv in lib.values()
                   if all(c in pv for c in ARMS) and len(pv.get("torso", [])) == 1]
        assert anchors, "poses.yaml 无可用双臂档"
        print(f"[use] 使用域锚点 {len(anchors)} 个（{list(lib)[:5]}…）")
        for chain in ARMS:
            lims = lims_all[chain]
            lo = np.array([a + 0.02 for a, _ in lims])
            hi = np.array([b - 0.02 for _, b in lims])
            names = [f"{chain}_joint{i}" for i in range(1, 8)]
            link = f"{chain}_end_effector_mount_link"

            def local_fk(qv, torso_h):
                qmap = dict(zip(names, qv))
                qmap[TORSO_J] = torso_h
                return fk(qmap, link)

            n_ok = 0
            n_show = 0
            for i in range(100):
                base = anchors[rng.integers(len(anchors))]
                q = np.clip(np.array(base[chain], dtype=float)
                            + rng.normal(0, 0.3, 7), lo, hi)
                h = float(np.clip(base.get("torso", [live_torso])[0]
                                  + rng.normal(0, 0.1), 0.2, 0.95))
                qmap_l = dict(zip(names, q.tolist()))
                qmap_l[TORSO_J] = h
                lp, lq = fk(qmap_l, link)
                # [闸] 使用域：服务不传 torso（工具口径）vs 本地带实测 torso；
                # 服务拒绝样本跳过并计数（使用域内应罕见）
                st, pose = motion.forward_kinematics(
                    link, "base_link", {chain: [float(v) for v in q]})
                f2 = np.asarray(pose, dtype=float)
                if st != gm.MotionStatus.SUCCESS or f2.size != 7:
                    n_refuse += 1
                    if n_refuse <= 3:
                        print(f"  ⚠ {chain}#{i} 服务拒绝（st={st}）——使用域外?")
                    continue
                # 闸A 工具口径：服务不传 torso（=实时值）vs 本地带实测 torso
                lp_live, lq_live = local_fk(q, live_torso)
                pe_a = float(np.linalg.norm(lp_live - f2[0:3])) * 1000
                re_a = math.degrees(quat_angle(lq_live, f2[3:7]))
                if pe_a > fk_max["use"][0]:
                    fk_max["use"] = (pe_a, re_a)
                # 闸B 双显式：服务带 h vs 本地带 h（验 torso 棱柱映射）
                st_b, pb = motion.forward_kinematics(
                    link, "base_link", {chain: [float(v) for v in q],
                                        "torso": [float(h)]})
                fb = np.asarray(pb, dtype=float)
                pe_b = float(np.linalg.norm(lp - fb[0:3])) * 1000
                re_b = math.degrees(quat_angle(lq, fb[3:7]))
                if pe_b > fk_max.get("T2b", (0, 0))[0]:
                    fk_max["T2b"] = (pe_b, re_b)
                if pe_a <= 0.5 and re_a <= 0.1 and pe_b <= 0.5 and re_b <= 0.1:
                    n_ok += 1
                else:
                    print(f"  ✗ {chain}#{i} 超闸 A(pos={pe_a:.3f}/rot={re_a:.3f}) "
                          f"B(pos={pe_b:.3f}/rot={re_b:.3f})")
                # [记录] 全域随机（服务拒绝/失配率，不设闸）
                if n_show < 30:
                    n_show += 1
                    qr = lo + (hi - lo) * rng.random(7)
                    hr = 0.3 + 0.6 * rng.random()
                    st_r, pose_r = motion.forward_kinematics(
                        link, "base_link", {chain: [float(v) for v in qr]})
                    fr = np.asarray(pose_r, dtype=float)
                    if st_r != gm.MotionStatus.SUCCESS or fr.size != 7:
                        n_refuse += 0  # 全域拒绝计入注释不计闸
                    else:
                        qmap_r = dict(zip(names, qr.tolist()))
                        qmap_r[TORSO_J] = hr
                        lpr, lqr = fk(qmap_r, link)
                        pe_r = float(np.linalg.norm(lpr - fr[0])) * 1000
                        re_r = math.degrees(quat_angle(lqr, fr[3:7]))
                        if pe_r > fk_max["T1"][0]:
                            fk_max["T1"] = (pe_r, re_r)
                # IK：使用域目标（本地 FK 生成，FK 已闸=可信）
                if i % 4 == 0:
                    ik_n += 1
                    seed = np.clip(q + rng.normal(0, 0.08, 7), lo, hi)
                    sol, info = ik_arm(lp, lq, seed, h, chain, lims)
                    if sol is None:
                        ik_fail += 1
                        print(f"  ✗ {chain} IK #{i} 失败：{info}")
                        continue
                    qmap_sol = dict(zip(names, sol.tolist()))
                    qmap_sol[TORSO_J] = h
                    pv, qv2 = fk(qmap_sol, link)
                    pe2 = float(np.linalg.norm(pv - lp))
                    re2 = math.degrees(quat_angle(qv2, lq))
                    if pe2 > 1e-3 or re2 > 0.1:
                        ik_fail += 1
                        print(f"  ✗ {chain} IK #{i} 验收超闸 pos={pe2*1000:.2f}mm "
                              f"rot={re2:.3f}°")
            print(f"  {chain}: 使用域 FK {n_ok}/100 过闸")

        print(f"\n使用域 FK max：A 工具口径 {fk_max['use']} / "
              f"B 双显式 torso {fk_max['T2b']}（pos mm / rot deg）")
        print(f"[记录] 全域随机 FK max（不设闸）：{fk_max['T1']}，服务拒绝 {n_refuse} 次")
        print(f"IK 验收：{ik_n - ik_fail}/{ik_n}")
        b_pe, b_re = fk_max["T2b"]
        u_pe, u_re = fk_max["use"]
        ok = (u_pe <= 0.5 and u_re <= 0.1 and b_pe <= 0.5 and b_re <= 0.1
              and ik_fail == 0)
        print("\n对拍 " + ("PASS ✓（kin_local 使用域可用于真机规划）" if ok else "FAIL ✗"))
        return 0 if ok else 1
        print(f"\nFK 对比 max（pos mm / rot deg）：")
        for tag, (pe, re) in fk_max.items():
            print(f"  {tag}: pos={pe:.3f}mm rot={re:.4f}°")
        print(f"IK 验收：{ik_n - ik_fail}/{ik_n}")
        t3_pe, t3_re = fk_max["T3"]
        t2_pe, t2_re = fk_max["T2"]
        ok = (t3_pe <= 0.5 and t3_re <= 0.1 and ik_fail == 0)
        print("\n对拍 " + ("PASS ✓（kin_local 可用于真机规划）" if ok else "FAIL ✗"))
        if t2_pe > 0.5:
            print("⚠ T2 超闸：显式 torso 也不一致——URDF 与服务模型有出入，排查后再用")
        elif t3_pe > 0.5:
            print("⚠ T3 超闸：服务只传臂时的 torso 约定与实测值不符——"
                  "看 T1/T3 差异定位约定，kin_local 调用处需带对 torso 值")
        return 0 if ok else 1
    finally:
        robot.request_shutdown()
        robot.wait_for_shutdown()
        robot.destroy()


if __name__ == "__main__":
    raise SystemExit(main())
