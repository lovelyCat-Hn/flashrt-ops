#!/usr/bin/env python
"""SLAM 点位标记与标签导航（S1 底盘）。

⚠ 本文件是 scripts/s1/nav/pns_point.py 的同步副本（取个好记的名字）。
正本在 nav/——mission/s1_nav_worker.py 常驻 worker import 的是它，功能
更新以正本为准，改完正本请同步这份（或直接删掉这份只留 nav/ 正本）。
两份共用同一点位文件 ~/holy/data/s1_nav_points.json。

PNS = 底盘导航规划服务的内部名（embosa 话题 /galbot/pns/*、C++ 类
aphropm::PNSInterface；SDK navigate_to_goal_v2 / check_path_reachability
的幕后服务），官方文档未给缩写全称。

子命令:
  record LABEL [--note TEXT] [--force]   把当前位姿存成标签 LABEL
  go LABEL [--speed V] [--omni] [--dry-run] [--timeout S] [--ignore-map]
                                         直接导航到该标签
  list                                    列出已录点位
  rm LABEL                                删除标签

可选参数:
  --file PATH      点位文件，默认 ~/holy/data/s1_nav_points.json
  --note TEXT      record 时写备注
  --force          record 时覆盖同名标签
  --speed V        本任务速度上限 m/s（x/y 同值，角速度取 1.5V，默认 0.2）
  --omni           提高全向规划优先级 omni_plan=True（S1 车尾为雷达盲区，倒车慎用）
  --dry-run        只做可达性查询，不下发运动
  --timeout S      单次任务超时，默认 120 s
  --ignore-map     点位录制时的地图与当前地图不一致也强制执行
  --relocal X Y YAW_DEG
                   进场先发初始位姿重锁（挪机/抬动后定位锁必断；已有锁则跳过；
                   估计值不必精确，激光匹配容错大）——record 与 go 通用

用法:
  cd ~/holy/scripts/s1/pose
  python nav_point.py record home --note "起点"
  python nav_point.py list
  python nav_point.py go home --speed 0.15
  python nav_point.py go home --dry-run
  python nav_point.py rm home

退出码: 0 成功 / 2 初始化或定位失败 / 3 不可达未下发 / 4 未到位 /
        5 控制器切换失败 / 6 标签不存在或重名 / 7 点位文件损坏 / 8 地图不一致

说明:
  record 只读取位姿，不切控制器、不下发运动，可在任意已定位时刻执行。
  go 走官方 navigate_to_goal_v2，绝对目标、pose_frame='map'，终点朝向取录制时的 yaw。
  点位按地图标识隔离：换图后旧点位会被判为地图不一致而拒绝执行。
  结束统一走 stop_navigation + 优雅三连 + os._exit（S1 退出段 segfault 教训）。
"""
import faulthandler
import json
import math
import os
import sys
import time

import numpy as np

SDK_LIB = "/userdata/update/manual_update/lib"
DEFAULT_FILE = os.path.expanduser("~/holy/data/s1_nav_points.json")
MAP_CUR = "/var/maps/cur"

faulthandler.dump_traceback_later(300, exit=True)

robot = None
nav = None


# ---------------------------------------------------------------- 点位文件

def now_iso():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def load_db(path):
    if not os.path.isfile(path):
        return {"schema": 1, "map": {}, "points": {}}
    try:
        with open(path, "r", encoding="utf-8") as f:
            db = json.load(f)
    except Exception as e:
        print("[file] 读取失败 %s：%s" % (path, e))
        return None
    if not isinstance(db, dict):
        print("[file] 格式异常（顶层不是对象）：%s" % path)
        return None
    db.setdefault("schema", 1)
    db.setdefault("map", {})
    db.setdefault("points", {})
    if not isinstance(db["points"], dict):
        print("[file] points 字段异常：%s" % path)
        return None
    return db


def save_db(path, db):
    d = os.path.dirname(os.path.abspath(path))
    if d and not os.path.isdir(d):
        os.makedirs(d, exist_ok=True)
    db["updated"] = now_iso()
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(db, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def current_map():
    """当前使用的地图标识：cur 软链真实目录名 + cleaned 点云的 mtime/size。"""
    cur = os.path.realpath(MAP_CUR)
    info = {"name": os.path.basename(cur), "dir": cur, "pcd_mtime": 0, "pcd_size": 0}
    pcd = os.path.join(cur, "global_cloud_cleaned.pcd")
    try:
        st = os.stat(pcd)
        info["pcd_mtime"] = int(st.st_mtime)
        info["pcd_size"] = int(st.st_size)
    except OSError:
        pass
    return info


def map_mismatch(saved, cur):
    """返回 None 表示一致，否则返回差异描述。"""
    if not saved or not cur:
        return None
    if saved.get("name") and cur.get("name") and saved["name"] != cur["name"]:
        return "地图目录 %s → %s" % (saved["name"], cur["name"])
    if saved.get("pcd_mtime") and cur.get("pcd_mtime") \
            and saved["pcd_mtime"] != cur["pcd_mtime"]:
        return "点云 mtime %d → %d" % (saved["pcd_mtime"], cur["pcd_mtime"])
    return None


# ---------------------------------------------------------------- 几何与 SDK

def yaw_of(pose):
    qx, qy, qz, qw = float(pose[3]), float(pose[4]), float(pose[5]), float(pose[6])
    return math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))


def pose_str(p):
    return "x=%+.3f y=%+.3f yaw=%+.2f°" % (
        float(p[0]), float(p[1]), math.degrees(yaw_of(p)))


def quat_from_yaw(yaw):
    return [0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)]


def sdk():
    if os.path.isdir(SDK_LIB) and SDK_LIB not in sys.path:
        sys.path.insert(0, SDK_LIB)
    import galbot_sdk.s1 as m
    return m


def do_relocal(est, timeout=20.0):
    """发初始位姿估计并轮询定位锁（挪机/抬动后锁必断；s1_base_move --relocal 同款）。"""
    x, y, yaw_deg = est
    p7 = [x, y, 0.0] + quat_from_yaw(math.radians(yaw_deg))
    print("[reloc] 发初始位姿 x=%+.2f y=%+.2f yaw=%+.1f°，轮询定位锁…" % (x, y, yaw_deg))
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            nav.relocalize(p7)
        except Exception as e:
            print("[reloc] relocalize 异常（重试）：%s" % e)
        time.sleep(0.5)
        try:
            if nav.is_localized():
                print("[reloc] 锁上（%.1fs）  %s"
                      % (time.time() - t0, pose_str(nav.get_current_pose())))
                return True
        except Exception:
            pass
    print("[reloc] 未锁上（%.0fs）——核对估计值，或手动 s1_base_move.py --relocal" % timeout)
    return False


def bring_up(need_ctrl, relocal_est=None):
    """初始化 SDK 并等待定位。need_ctrl=True 时按官方顺序切 POSE 控制器。

    会话复用（s1_nav_worker 常驻模式，2026-11-12）：robot/nav 已在时跳过
    SDK 重建（init+1.5s 等待），只做每腿必做的切换+定位确认——省的是进程
    冷启动，安全闸（切换/is_localized）一项不省。CLI 首次调用 robot=None
    走原路径，行为逐位不变。
    """
    global robot, nav
    m = sdk()
    if robot is None or nav is None:
        robot = m.GalbotRobot()
        if not robot.init():
            print("[init] robot.init 失败")
            return None, 2
        nav = m.GalbotNavigation()
        if not nav.init():
            print("[init] nav.init 失败")
            return None, 2
        time.sleep(1.5)

    if need_ctrl:
        st = robot.switch_controller(m.S1ControllerName.SWERVE_CHASSIS_POSE_CTRL)
        print("[ctrl] switch_controller(SWERVE_CHASSIS_POSE_CTRL) →", st)
        if st != m.ControlStatus.SUCCESS:
            print("[ctrl] 控制器切换失败，中止")
            return None, 5

    if relocal_est is not None:
        try:
            locked_now = bool(nav.is_localized())
        except Exception:
            locked_now = False
        if not locked_now:
            # s1_base_move 同款前置（缺这步 relocalize 不收敛——重定位要吃
            # 底盘控制器的里程计流，record 路径原本不启动控制器）：
            # start_controller 窄域名会 INVALID_INPUT（G1 案），必须 'all'
            st_all = robot.start_controller("all")
            print("[reloc] start_controller('all') →", st_all)
            st_sw = robot.switch_controller(m.S1ControllerName.SWERVE_CHASSIS_POSE_CTRL)
            print("[reloc] switch_controller(SWERVE_CHASSIS_POSE_CTRL) →", st_sw)
            if not do_relocal(relocal_est):
                return None, 2

    ok = False
    for _ in range(20):
        try:
            if nav.is_localized():
                ok = True
                break
        except Exception:
            pass
        time.sleep(0.5)
    print("[loc] is_localized →", ok)
    if not ok:
        print("[loc] 未定位，中止（先在应用侧或 tools 侧完成初始定位）")
        return None, 2
    return m, 0


# ---------------------------------------------------------------- 子命令

def do_list(opts):
    db = load_db(opts["file"])
    if db is None:
        return 7
    pts = db["points"]
    mp = db.get("map") or {}
    print("[file] %s" % opts["file"])
    print("[map]  %s" % (mp.get("name") or "（未记录）"))
    if not pts:
        print("[list] 暂无点位")
        return 0
    print("[list] 共 %d 个点位" % len(pts))
    print("%-18s %9s %9s %8s  %-19s %s"
          % ("标签", "x", "y", "yaw°", "创建时间", "备注"))
    for label in sorted(pts):
        p = pts[label]
        print("%-18s %+9.3f %+9.3f %+8.2f  %-19s %s"
              % (label, float(p.get("x", 0.0)), float(p.get("y", 0.0)),
                 float(p.get("yaw_deg", 0.0)),
                 str(p.get("created", "")).replace("T", " "),
                 p.get("note", "")))
    return 0


def do_rm(opts, labels):
    db = load_db(opts["file"])
    if db is None:
        return 7
    rc = 0
    for label in labels:
        p = db["points"].pop(label, None)
        if p is None:
            print("[rm] 标签不存在：%s" % label)
            rc = 6
        else:
            print("[rm] 已删除 %s（原 x=%+.3f y=%+.3f yaw=%+.2f°）"
                  % (label, float(p.get("x", 0.0)), float(p.get("y", 0.0)),
                     float(p.get("yaw_deg", 0.0))))
    save_db(opts["file"], db)
    print("[file] %s（剩余 %d 个点位）" % (opts["file"], len(db["points"])))
    return rc


def do_record(opts, label):
    db = load_db(opts["file"])
    if db is None:
        return 7
    old = db["points"].get(label)
    if old is not None and not opts["force"]:
        print("[record] 标签已存在：%s（x=%+.3f y=%+.3f yaw=%+.2f°），"
              "如需覆盖加 --force"
              % (label, float(old.get("x", 0.0)), float(old.get("y", 0.0)),
                 float(old.get("yaw_deg", 0.0))))
        return 6

    m, rc = bring_up(need_ctrl=False, relocal_est=opts["relocal"])
    if m is None:
        return rc

    p = nav.get_current_pose()
    yaw = yaw_of(p)
    mp = current_map()
    rec = {
        "x": round(float(p[0]), 4),
        "y": round(float(p[1]), 4),
        "z": 0.0,
        "yaw_deg": round(math.degrees(yaw), 3),
        "created": now_iso(),
        "note": opts["note"],
        "map": mp,
    }
    db["points"][label] = rec
    db["map"] = mp
    save_db(opts["file"], db)

    print("[point] 已记录 %s  %s" % (label, pose_str(p)))
    if opts["note"]:
        print("[point] 备注：%s" % opts["note"])
    print("[map]  %s（%s）" % (mp["name"], mp["dir"]))
    print("[file] %s（共 %d 个点位）" % (opts["file"], len(db["points"])))
    if old is not None:
        print("[record] 已覆盖旧值 x=%+.3f y=%+.3f yaw=%+.2f°"
              % (float(old.get("x", 0.0)), float(old.get("y", 0.0)),
                 float(old.get("yaw_deg", 0.0))))
    return 0


def do_go(opts, label):
    db = load_db(opts["file"])
    if db is None:
        return 7
    pt = db["points"].get(label)
    if pt is None:
        print("[go] 标签不存在：%s（可用 list 查看已录点位）" % label)
        return 6

    cur = current_map()
    diff = map_mismatch(pt.get("map") or {}, cur)
    if diff:
        print("[map] 警告：点位录制时的地图与当前不一致（%s）" % diff)
        print("[map] 当前 %s" % cur["name"])
        if not opts["ignore_map"]:
            print("[map] 目标坐标可能已失效，确认无碍后加 --ignore-map 强制执行")
            return 8

    gx = float(pt["x"])
    gy = float(pt["y"])
    gyaw = math.radians(float(pt.get("yaw_deg", 0.0)))
    print("[point] 目标 %s  x=%+.3f y=%+.3f yaw=%+.2f°%s"
          % (label, gx, gy, math.degrees(gyaw),
             ("  备注：" + pt["note"]) if pt.get("note") else ""))

    m, rc = bring_up(need_ctrl=True, relocal_est=opts["relocal"])
    if m is None:
        return rc

    p0 = nav.get_current_pose()
    print("[pose] 起点 " + pose_str(p0))
    dist = math.hypot(gx - float(p0[0]), gy - float(p0[1]))
    print("[goal] 直线距离 %.3f m" % dist)

    goal = np.array([gx, gy, 0.0] + quat_from_yaw(gyaw), dtype=np.float64)
    try:
        reach = bool(nav.check_path_reachability(goal, p0))
    except Exception as e:
        reach = None
        print("[reach] 查询异常：%s" % e)
    print("[reach] check_path_reachability →", reach)

    if opts["dry"]:
        print("[dry-run] 不下发运动")
        return 0
    if reach is False:
        print("[reach] pns 判不可达，不下发")
        return 3

    speed = opts["speed"]
    max_vel = np.array([speed, speed, min(0.5, speed * 1.5)], dtype=np.float64)
    timeout = opts["timeout"]
    print("[nav] 下发 pose_frame=map omni_plan=%s max_vel=%s timeout=%.0fs "
          "collision_check=%s"
          % (opts["omni"], max_vel.round(3).tolist(), timeout,
             "off" if opts["no_col"] else "on"))

    t0 = time.time()
    res = nav.navigate_to_goal_v2(goal, max_vel, pose_frame="map",
                                  enable_collision_check=not opts["no_col"],
                                  is_blocking=False,
                                  timeout=timeout, omni_plan=opts["omni"])
    print("[nav] 返回", res)

    # 非阻塞模式下 check_goal_arrival 不随任务完成刷新，主判据=「平台真停 +
    # 目标残差 + 终点航向」三件。11-12 修：原地转动也算进展——pns 会自选
    # rotate→drive→align 三段路径（13:34 实录：旧判据把掉头段当「位移平台」
    # 2.6s 掐腿 rc=4；把到站航向对准段当「到位」rc=0 放行，方向差 106/130°，
    # 且 finally stop_navigation 把对准腰斩）。转动阈值 0.4°/0.4s 采样≈1°/s；
    # 成功航向容差 10°
    still = 0.0
    best = 0.0
    stopped = False
    arrived_sdk = False
    last_print = 0.0
    prev_yaw = None
    while time.time() - t0 < timeout:
        time.sleep(0.4)
        try:
            p = nav.get_current_pose()
        except Exception:
            continue
        el = time.time() - t0
        travelled = math.hypot(float(p[0]) - float(p0[0]), float(p[1]) - float(p0[1]))
        yaw = yaw_of(p)
        turning = prev_yaw is not None and abs(math.degrees(math.atan2(
            math.sin(yaw - prev_yaw), math.cos(yaw - prev_yaw)))) > 0.4
        prev_yaw = yaw
        if travelled > best + 0.004 or turning:
            best = max(best, travelled)
            still = 0.0
        else:
            still += 0.4
        if el - last_print >= 1.0:
            last_print = el
            print("  [%5.1fs] 已走 %.3f m  剩 %.3f m  %s"
                  % (el, travelled,
                     math.hypot(float(p[0]) - gx, float(p[1]) - gy), pose_str(p)),
                  flush=True)
        try:
            if nav.check_goal_arrival():
                arrived_sdk = True
                break
        except Exception:
            pass
        if still >= 1.6 and el > 8.0:
            stopped = True
            break

    el = time.time() - t0
    try:
        p1 = nav.get_current_pose()
    except Exception:
        p1 = None
    if p1 is not None:
        net = math.hypot(float(p1[0]) - float(p0[0]), float(p1[1]) - float(p0[1]))
        resid = math.hypot(float(p1[0]) - gx, float(p1[1]) - gy)
        yaw_err = abs(math.degrees(math.atan2(
            math.sin(yaw_of(p1) - gyaw), math.cos(yaw_of(p1) - gyaw))))
        print("[pose] 终点 " + pose_str(p1))
        print("[pose] 净位移 %.3f m  用时 %.1f s  平均 %.3f m/s"
              % (net, el, net / max(el, 1e-3)))
        print("[nav] 目标残差 %.3f m（判据 ≤ 0.06）  yaw 误差 %.2f°（判据 ≤ 10）  "
              "平台判据 stopped=%s"
              % (resid, yaw_err, stopped))
        arrived = arrived_sdk or (stopped and resid <= 0.06
                                  and yaw_err <= 10.0)
    else:
        arrived = arrived_sdk
    print("[nav] 到位" if arrived else "[nav] 未确认到位")
    return 0 if arrived else 4


def do_creep(opts, label):
    """速度直控蠕进到点位（navigate_with_velocity 闭环）。

    用途：整机身碰撞检查把手臂/held 件当障碍（臂前伸+料台近距，12-18
    实证 x≈0.53 顶死）时，go/navigate_to_goal 家族无可绕过——运行期
    check_collision 在导航服务侧（sdk_navi_config.json），--no-col 只关
    目标层。creep 绕开规划器：速度直控+逐调用关碰撞检查，贴点蠕进。
    ⚠ 只在肉眼确认路径无实物障碍时用（关闭的正是模型-点云碰撞检查）。
    """
    db = load_db(opts["file"])
    if db is None:
        return 7
    pt = db["points"].get(label)
    if pt is None:
        print("[creep] 标签不存在：%s（可用 list 查看已录点位）" % label)
        return 6
    cur = current_map()
    diff = map_mismatch(pt.get("map") or {}, cur)
    if diff and not opts["ignore_map"]:
        print("[map] 点位录制地图与当前不一致（%s），确认无碍加 --ignore-map" % diff)
        return 8
    gx, gy = float(pt["x"]), float(pt["y"])

    m, rc = bring_up(need_ctrl=True, relocal_est=opts["relocal"])
    if m is None:
        return rc

    p0 = nav.get_current_pose()
    print("[pose] 起点 " + pose_str(p0))
    resid = math.hypot(gx - float(p0[0]), gy - float(p0[1]))
    spd = min(0.08, float(opts["speed"]))          # 蠕进限速 ≤8cm/s
    tol = 0.05
    timeout = min(float(opts["timeout"]), 90.0)
    print("[point] 目标 %s x=%+.3f y=%+.3f  残差 %.3f m → 蠕进 @≤%.0fmm/s"
          "  判据 ≤%.0fmm  超时 %.0fs" % (label, gx, gy, resid, spd * 1000,
                                          tol * 1000, timeout))
    if opts["dry"]:
        print("[dry-run] 不下发运动")
        return 0
    if resid <= tol:
        print("[creep] 已在点位（残差 ≤%.0fmm），无需蠕进" % (tol * 1000))
        return 0
    input("⚠ creep 绕过整机碰撞检查（速度直控）。确认路径肉眼无阻后回车…")

    t0 = time.time()
    best, stall = resid, 0.0
    last_print = 0.0
    try:
        while time.time() - t0 < timeout:
            time.sleep(0.5)
            try:
                p = nav.get_current_pose()
            except Exception:
                continue
            px, py = float(p[0]), float(p[1])
            resid = math.hypot(gx - px, gy - py)
            el = time.time() - t0
            if resid <= tol:
                print("[creep] 到位（%.1fs，残差 %.3f m）" % (el, resid))
                return 0
            if resid > best - 0.004:
                stall += 0.5
                if stall >= 3.0:
                    print("[creep] 3s 无进展（残差 %.3f m）——前方疑似真实"
                          "障碍或保护性停止，停发不硬顶" % resid)
                    return 4
            else:
                best, stall = resid, 0.0
            if el - last_print >= 1.0:
                last_print = el
                print("  [%5.1fs] 剩 %.3f m  %s" % (el, resid, pose_str(p)),
                      flush=True)
            # 速度：方向*速率，接近点位线性减速（0.3m 内减半程）
            v = spd * min(1.0, resid / 0.3)
            dx, dy = (gx - px) / resid, (gy - py) / resid
            yaw = yaw_of(p)
            vx = math.cos(yaw) * dx * v + math.sin(yaw) * dy * v
            vy = -math.sin(yaw) * dx * v + math.cos(yaw) * dy * v
            nav.navigate_with_velocity(vx, vy, 0.0, duration_s=0.6,
                                       enable_collision_check=False)
        print("[creep] 超时（%.0fs），残差 %.3f m" % (timeout, resid))
        return 4
    except KeyboardInterrupt:
        print("\n[creep] 中断，立即停发")
        return 130
    finally:
        try:
            nav.stop_navigation()
        except Exception:
            pass


# ---------------------------------------------------------------- 入口

def parse(argv):
    opts = {"file": DEFAULT_FILE, "note": "", "force": False, "speed": 0.2,
            "omni": False, "dry": False, "timeout": 120.0, "ignore_map": False,
            "no_col": False, "relocal": None}
    pos = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--file":
            opts["file"] = argv[i + 1]; i += 2
        elif a == "--note":
            opts["note"] = argv[i + 1]; i += 2
        elif a == "--force":
            opts["force"] = True; i += 1
        elif a == "--speed":
            opts["speed"] = float(argv[i + 1]); i += 2
        elif a == "--omni":
            opts["omni"] = True; i += 1
        elif a == "--dry-run":
            opts["dry"] = True; i += 1
        elif a == "--timeout":
            opts["timeout"] = float(argv[i + 1]); i += 2
        elif a == "--ignore-map":
            opts["ignore_map"] = True; i += 1
        elif a == "--no-col":
            # 关导航执行期碰撞检查（12-16：贴墙站位点如 pick_1 离料架墙
            # 0.42m < chassis_radius 0.591m，碰撞检查开着永远进不去；
            # 现场确认无实物后临时用，用完恢复默认）
            opts["no_col"] = True; i += 1
        elif a == "--relocal":
            opts["relocal"] = [float(v) for v in argv[i + 1:i + 4]]; i += 4
        elif a in ("-h", "--help"):
            print(__doc__)
            sys.exit(0)
        else:
            pos.append(a); i += 1
    return opts, pos


def main():
    opts, pos = parse(sys.argv[1:])
    if not pos:
        print(__doc__)
        return 2
    cmd = pos[0]
    if cmd == "list":
        return do_list(opts)
    if cmd == "rm":
        if len(pos) < 2:
            print("[rm] 缺少标签，用法：rm LABEL [LABEL ...]")
            return 2
        return do_rm(opts, pos[1:])
    if cmd == "record":
        if len(pos) < 2:
            print("[record] 缺少标签，用法：record LABEL [--note TEXT] [--force]")
            return 2
        return do_record(opts, pos[1])
    if cmd == "go":
        if len(pos) < 2:
            print("[go] 缺少标签，用法：go LABEL [--speed V] [--omni] [--dry-run]")
            return 2
        return do_go(opts, pos[1])
    if cmd == "creep":
        if len(pos) < 2:
            print("[creep] 缺少标签，用法：creep LABEL [--speed V] [--dry-run]")
            return 2
        return do_creep(opts, pos[1])
    print("[cmd] 未知子命令：%s（可用 record / go / creep / list / rm）" % cmd)
    return 2


if __name__ == "__main__":   # s1_nav_worker 常驻导入护栏（2026-11-12）：
    rc = 2                   # import 本模块不再触发 main/os._exit；CLI 路径逐位不变
    try:
        rc = main()
    except Exception:
        import traceback
        traceback.print_exc()
    finally:
        try:
            if nav is not None:
                nav.stop_navigation()
        except Exception as e:
            print("[exit] stop_navigation 异常（忽略）：%s" % e)
        try:
            if robot is not None:
                robot.request_shutdown()
                robot.wait_for_shutdown()
                robot.destroy()
                print("[exit] 优雅三连完成")
        except Exception as e:
            print("[exit] 关闭异常（忽略）：%s" % e)
    print("[exit] rc=%d" % rc, flush=True)
    os._exit(rc)
