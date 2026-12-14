"""kin_local.py — 离线运动学（零服务依赖，2026-12-11）：URDF 链式 FK + 数值 IK。

目的：数采模式无 service_motion_plan，SDK FK/IK 不可用——本模块用仓内孪生
URDF（s1_body_control/s1_twin_ready.urdf，S1 标定版 R002AAFF21AA0063）提供
等价能力，pose/ 工具在 motion 服务缺位时落到这里。

FK 约定：base_link 系，qmap 须含链上全部活动关节——臂链 = 该臂 7 关节 +
torso_lift_joint1（米制升降；臂挂 torso 上，base_link 系 FK 必须带 torso
高度，漏了位置错几十厘米）。返回 (pos[3], quat[4] xyzw)，SDK 同约定。

IK：阻尼最小二乘 + LM（sync_stand.gn_refine 同款配方），种子=当前关节，
限位 clamp（teleop toml 权威值），收敛判据 pos<1mm/rot<1mrad。

⚠ 上线闸：`probes/kin_validate.py` 在 WORKING 模式（service_motion_plan 在
跑）对拍通过前，本模块视为未验证——绿之前勿用于真机运动规划。
自检（纯数学零服务，可随时跑）：
  python kin_local.py --selftest
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

URDF_PATH = Path(__file__).resolve().parents[1] / "s1_body_control" / "s1_twin_ready.urdf"
TORSO_J = "torso_lift_joint1"
LIM_TOML_DIR = Path("/data/galbot/config/teleop/SingoriX/real/galbot_s1-v2.0")

_URDF_CACHE: dict | None = None


def load_limits():
    """双臂关节限位（teleop toml 权威值）：{chain: [(plb,pub)×7]}；读不到={}。"""
    import re
    out = {}
    for side in ("left", "right"):
        path = LIM_TOML_DIR / f"{side}_arm_pvt_ctrl.toml"
        try:
            txt = path.read_text(encoding="utf-8")
            plb = [float(x) for x in re.findall(r"limit_plb\s*=\s*(-?\d+\.?\d*)", txt)]
            pub = [float(x) for x in re.findall(r"limit_pub\s*=\s*(-?\d+\.?\d*)", txt)]
            if len(plb) >= 7 and len(pub) >= 7:
                out[f"{side}_arm"] = list(zip(plb[:7], pub[:7]))
        except Exception:
            pass
    return out


def _load_urdf(urdf_path=URDF_PATH):
    global _URDF_CACHE
    if _URDF_CACHE is not None and _URDF_CACHE.get("path") == str(urdf_path):
        return _URDF_CACHE
    root = ET.parse(str(urdf_path)).getroot()
    joints, child_of, parent_of = {}, {}, {}
    for j in root.findall("joint"):
        origin = j.find("origin")
        xyz = (np.array([float(v) for v in (origin.get("xyz", "0 0 0")).split()])
               if origin is not None else np.zeros(3))
        rpy = ([float(v) for v in (origin.get("rpy", "0 0 0")).split()]
               if origin is not None else [0.0, 0.0, 0.0])
        ax = j.find("axis")
        axis = ([float(v) for v in ax.get("xyz").split()]
                if ax is not None else [0.0, 0.0, 1.0])
        name = j.get("name")
        joints[name] = dict(type=j.get("type"), xyz=xyz, rpy=rpy, axis=axis)
        child_of[j.find("child").get("link")] = name
        parent_of[name] = j.find("parent").get("link")
    _URDF_CACHE = dict(path=str(urdf_path), joints=joints,
                       child_of=child_of, parent_of=parent_of)
    return _URDF_CACHE


def _rpy_to_mat(r, p, y):
    cr, sr, cp, sp, cy, sy = (math.cos(r), math.sin(r), math.cos(p),
                              math.sin(p), math.cos(y), math.sin(y))
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def _axis_angle_to_mat(axis, q):
    a = np.asarray(axis, dtype=float)
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(q) * K + (1 - math.cos(q)) * (K @ K)


def _mat_to_quat(R):
    t = R.trace()
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        w, x, y, z = 0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, \
            (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] >= R[1, 1] and R[0, 0] >= R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w, x, y, z = (R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, \
            (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] >= R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w, x, y, z = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, 0.25 * s, \
            (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w, x, y, z = (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s, \
            (R[1, 2] + R[2, 1]) / s, 0.25 * s
    q = np.array([x, y, z, w])
    return q / np.linalg.norm(q)


def quat_angle(qa, qb):
    d = abs(float(np.dot(np.asarray(qa) / np.linalg.norm(qa),
                         np.asarray(qb) / np.linalg.norm(qb))))
    return 2.0 * math.acos(min(1.0, d))


def fk(qmap, target_link, urdf_path=URDF_PATH):
    """URDF 链式 FK：target_link 相对 base_link 的 (pos[3], quat[4] xyzw)。
    qmap = {关节名: 角值}；revolute/continuous=rad、prismatic=米。链上活动
    关节缺 qmap 时按 0 处理（torso 漏传 = 升降 0，位置必错——勿漏）。"""
    ud = _load_urdf(urdf_path)
    joints, child_of, parent_of = ud["joints"], ud["child_of"], ud["parent_of"]
    chain, link = [], target_link
    while link in child_of:
        jn = child_of[link]
        chain.append(jn)
        link = parent_of[jn]
    if link != "base_link":
        raise ValueError(f"{target_link} 链未到达 base_link（止于 {link}）")
    chain.reverse()
    T = np.eye(4)
    for jn in chain:
        jd = joints[jn]
        Tj = np.eye(4)
        Tj[:3, :3] = _rpy_to_mat(*jd["rpy"])
        Tj[:3, 3] = jd["xyz"]
        q = qmap.get(jn)
        Td = np.eye(4)
        if q is not None:
            if jd["type"] in ("revolute", "continuous"):
                Td[:3, :3] = _axis_angle_to_mat(jd["axis"], q)
            elif jd["type"] == "prismatic":
                a = np.asarray(jd["axis"], dtype=float)
                Td[:3, 3] = a / np.linalg.norm(a) * q
        T = T @ Tj @ Td
    return T[:3, 3].copy(), _mat_to_quat(T[:3, :3])


def ik_arm(tgt_pos, tgt_quat, q_seed, torso_h, chain="right_arm", lims=None,
           iters=80, pos_tol=1e-3, rot_tol=1e-3, restarts=3):
    """臂链数值 IK（torso 钉在 torso_h）：返回 (q7 or None, 误差描述)。
    DLS+LM：残差=[位置差3, 姿态差3]（gn_refine 同款），步幅帽 0.05，
    限位 clamp（留 10mrad 边），只接受残差下降步；LM 停滞时用小扰动种子
    多重启（增量场景上一拍附近重磨，代价毫秒级）。"""
    tgt_quat = np.asarray(tgt_quat, dtype=float)
    tgt_quat = tgt_quat / np.linalg.norm(tgt_quat)
    names = [f"{chain}_joint{i}" for i in range(1, 8)]
    q0 = np.array(q_seed, dtype=float)
    if lims is None:
        lims = load_limits().get(chain)
    rng = np.random.default_rng(20261211 + int(round(float(np.sum(np.abs(q0))) * 1e4)))

    def fk_arm(qv):
        qmap = {names[k]: float(qv[k]) for k in range(7)}
        qmap[TORSO_J] = float(torso_h)
        return fk(qmap, f"{chain}_end_effector_mount_link")

    def resid(qv):
        p, quat = fk_arm(qv)
        Re = quat_to_R(tgt_quat) @ quat_to_R(quat).T
        tr = min(1.0, max(-1.0, (float(np.trace(Re)) - 1.0) / 2.0))
        ang = math.acos(tr)
        if ang < 1e-8:
            e_r = np.zeros(3)
        else:
            e_r = ang / (2.0 * math.sin(ang)) * np.array(
                [Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]])
        return np.concatenate([p - np.asarray(tgt_pos, dtype=float), e_r])

    best_q, best_info, best_info_n = None, "未迭代", float("inf")
    for attempt in range(restarts):
        q = q0.copy() if attempt == 0 else np.clip(
            q0 + rng.normal(0, 0.08, 7),
            [a + 0.01 for a, _ in lims] if lims else None,
            [b - 0.01 for _, b in lims] if lims else None)
        e = resid(q)
        lam = 1e-3
        for _ in range(iters):
            if (float(np.linalg.norm(e[0:3])) < pos_tol
                    and float(np.linalg.norm(e[3:6])) < rot_tol):
                return q, f"收敛 pos={np.linalg.norm(e[0:3])*1000:.2f}mm"
            J = np.zeros((6, 7))
            for k in range(7):
                dq = np.zeros(7)
                dq[k] = 1e-5
                J[:, k] = (resid(q + dq) - e) / 1e-5
            ok = False
            for _try in range(6):
                dq_f = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(6), e)
                nn = float(np.linalg.norm(dq_f))
                if nn > 0.05:
                    dq_f *= 0.05 / nn
                qt = q - dq_f
                if lims:
                    for k in range(7):
                        plb, pub = lims[k]
                        qt[k] = min(max(qt[k], plb + 0.01), pub - 0.01)
                et = resid(qt)
                if float(np.linalg.norm(et)) < float(np.linalg.norm(e)):
                    q, e = qt, et
                    lam = max(lam * 0.3, 1e-6)
                    ok = True
                    break
                lam *= 10
            if not ok:
                break
        en = float(np.linalg.norm(e))
        if en < best_info_n:
            best_q, best_info_n = q.copy(), en
        best_info = (f"pos={np.linalg.norm(e[0:3])*1000:.1f}mm "
                     f"rot={math.degrees(float(np.linalg.norm(e[3:6]))):.2f}°")
    return None, f"{restarts} 次重启皆停滞（末次 {best_info}）"


def quat_to_R(qv):
    x, y, z, w = np.asarray(qv, dtype=float) / np.linalg.norm(qv)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _selftest():
    """纯数学自检（零服务）：链解析/小偏移往返（闸）/增量走步回归（闸）/
    大偏移重启（仅报告）。闸档按实际用法设计——增量运动种子=上一拍解、
    目标挪毫米级；大偏移随机重启本就非本模块用途。"""
    assert URDF_PATH.exists(), f"缺 URDF：{URDF_PATH}"
    lims_all = load_limits()
    assert set(lims_all) == {"right_arm", "left_arm"}, f"限位读缺：{list(lims_all)}"
    rng = np.random.default_rng(20261211)
    n_fail = 0
    for chain in ("right_arm", "left_arm"):
        lims = lims_all[chain]
        lo = np.array([a + 0.02 for a, _ in lims])
        hi = np.array([b - 0.02 for _, b in lims])
        names = [f"{chain}_joint{i}" for i in range(1, 8)]

        def fk_q(qv, torso_h):
            qmap = dict(zip(names, qv))
            qmap[TORSO_J] = torso_h
            return fk(qmap, f"{chain}_end_effector_mount_link")

        # -- 闸1：小偏移往返（种子偏 sigma=0.05rad，贴近相邻拍差异）--
        n_ok = 0
        for _ in range(40):
            q = lo + (hi - lo) * rng.random(7)
            torso_h = 0.3 + 0.6 * rng.random()
            p, quat = fk_q(q, torso_h)
            assert np.all(np.isfinite(p)) and np.all(np.isfinite(quat))
            seed = np.clip(q + rng.normal(0, 0.05, 7), lo, hi)
            sol, info = ik_arm(p, quat, seed, torso_h, chain, lims)
            if sol is None:
                n_fail += 1
                print(f"  ✗ {chain} 小偏移往返失败：{info}")
                continue
            p2, q2 = fk_q(sol, torso_h)
            pe = float(np.linalg.norm(p2 - p)) * 1000
            re = math.degrees(quat_angle(q2, quat))
            for k in range(7):
                assert lims[k][0] + 0.005 <= sol[k] <= lims[k][1] - 0.005, \
                    f"{chain} j{k+1} 超限位 {sol[k]}"
            if pe < 1.0 and re < 0.1:
                n_ok += 1
            else:
                n_fail += 1
                print(f"  ✗ {chain} 往返残差 pos={pe:.2f}mm rot={re:.3f}°")
        print(f"  {chain}: 小偏移往返 {n_ok}/40（闸<1mm/<0.1°）")

        # -- 闸2：增量走步回归（center 同型：30 步 x 3mm 水平，种子=上拍解；
        #    起点=poses.yaml 存档站位±噪声（实战起点必在中域）+步向 0.8 回收
        #    偏置——随机全域起点会落在伸臂包络上，非本模块用途）--
        import yaml
        lib = yaml.safe_load(Path(__file__).with_name("poses.yaml")
                             .read_text(encoding="utf-8"))["poses"]
        base_pose = None
        for pv in lib.values():
            if chain in pv and len(pv[chain]) == 7:
                base_pose = pv
                break
        assert base_pose is not None, "poses.yaml 无可用双臂档"
        q = np.clip(np.array(base_pose[chain], dtype=float)
                    + rng.normal(0, 0.25, 7), lo, hi)
        torso_h = float(np.clip(base_pose.get("torso", [0.5])[0], 0.3, 0.9))
        p, quat = fk_q(q, torso_h)
        p0 = p.copy()
        walk_fail = 0
        for _ in range(30):
            step = rng.normal(0, 1, 3)
            back = p0[0:2] - p[0:2]
            nb = float(np.linalg.norm(back))
            if nb > 1e-6:
                step[0:2] += 0.8 * back / nb
            step[2] = 0.0
            step /= np.linalg.norm(step)
            tp = p + step * 0.003
            sol, info = ik_arm(tp, quat, q, torso_h, chain, lims)
            if sol is None:
                walk_fail += 1
                print(f"  ✗ {chain} 增量步失败@{info}")
                break
            p2, q2 = fk_q(sol, torso_h)
            if (float(np.linalg.norm(p2 - tp)) > 1e-3
                    or math.degrees(quat_angle(q2, quat)) > 0.1):
                walk_fail += 1
                print(f"  ✗ {chain} 增量步残差超闸")
                break
            q, p = sol, p2
        if walk_fail:
            n_fail += 1
        print(f"  {chain}: 增量走步 30 步 {'全通过 ✓' if not walk_fail else '失败 ✗'}")

        # -- 报告档：大偏移随机重启（sigma=0.25，非用途仅观测）--
        n_ok = 0
        for _ in range(20):
            q = lo + (hi - lo) * rng.random(7)
            torso_h = 0.3 + 0.6 * rng.random()
            p, quat = fk_q(q, torso_h)
            seed = np.clip(q + rng.normal(0, 0.25, 7), lo, hi)
            sol, info = ik_arm(p, quat, seed, torso_h, chain, lims)
            if sol is not None:
                p2, q2 = fk_q(sol, torso_h)
                if (float(np.linalg.norm(p2 - p)) < 1e-3
                        and math.degrees(quat_angle(q2, quat)) < 0.1):
                    n_ok += 1
        print(f"  {chain}: 大偏移重启 {n_ok}/20（仅报告，非闸）")
    print("自检 " + ("通过 ✓" if n_fail == 0 else f"失败 {n_fail} 例 ✗"))
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="离线运动学自检（零服务）")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        raise SystemExit(_selftest())
    print(__doc__)
