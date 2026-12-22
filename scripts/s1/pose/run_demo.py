"""S1 场景一。启动即导航并预热模型，推理、姿态编排、倒车前各确认一次。"""
import argparse
from contextlib import contextmanager
from datetime import datetime
import os
from pathlib import Path
import re
import select
import signal
import socket
import subprocess
import sys
import termios
import tty


HOLY = Path.home() / "holy"
SCRIPTS = HOLY / "scripts/s1"
PYTHON = Path.home() / "miniforge3/envs/flash_pyrt311/bin/python"


def read_key(*children):
    key = os.read(sys.stdin.fileno(), 1)
    if key in (b"q", b"Q", b"", b"\x04"):
        # Ctrl+C 由终端直接发送给整个前台进程组，q 则需要主动通知子进程。
        for child in children:
            child.send_signal(signal.SIGINT)
        raise KeyboardInterrupt
    return key


def read_key_fwd(keys):
    """推理阶段的按键：回车转发确认；q/Q 转发给子进程的 QuitWatcher
    （os._exit(2) 手动停语义）；EOF/Ctrl-D 仍视作中止。"""
    key = os.read(sys.stdin.fileno(), 1)
    if key in (b"", b"\x04"):
        raise KeyboardInterrupt
    if key in (b"\r", b"\n"):
        keys.write(b"\n")
    elif key in (b"q", b"Q"):
        keys.write(key)


@contextmanager
def start_step(relative_path, *args, pass_fds=()):
    script = SCRIPTS / relative_path
    env = dict(os.environ, PYTHONPATH="/data/galbot/lib")
    # 推理的 QuitWatcher 需要终端。只转发回车，避免原脚本 input() 把 q 当作确认。
    master, slave = os.openpty()
    with os.fdopen(master, "wb", buffering=0) as keys, os.fdopen(slave, "rb") as stdin:
        tty.setcbreak(stdin)
        with subprocess.Popen([PYTHON, script, *args], cwd=script.parent,
                              env=env, stdin=stdin, pass_fds=pass_fds) as child:
            stdin.close()
            try:
                yield child, keys
            finally:
                # 任一退出路径（兄弟进程失败/Ctrl-C/全链结束）都收尾：
                # SIGINT 优雅停（QuitWatcher 通道），3s 不走就 SIGKILL——
                # torch/C++ 长 C 段可能饿死监听线程，孤儿进程比硬杀更糟。
                if child.poll() is None:
                    child.send_signal(signal.SIGINT)
                    try:
                        child.wait(timeout=3.0)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        try:
                            child.wait(timeout=2.0)
                        except subprocess.TimeoutExpired:
                            pass


def check_exit(child):
    rc = child.wait()
    if rc:
        raise SystemExit(f"{child.args[1].name} 退出码 {rc}，流程中止。")


def interact(child, keys):
    # 伪终端仅作输入。子进程关闭从端后主端变为可读。
    while keys not in select.select([keys, sys.stdin], [], [])[0]:
        if read_key(child) in (b"\r", b"\n"):
            keys.write(b"\n")
    check_exit(child)


def run_step(title, relative_path, *args):
    print(f"\n{title}", flush=True)
    with start_step(relative_path, *args) as step:
        interact(*step)


def interact_manual_stop(child, keys):
    """推理阶段专用：q 转发给子进程 QuitWatcher（os._exit(2) 手动停语义），
    退出码原样返回由调用方解释，不在此判失败。"""
    while keys not in select.select([keys, sys.stdin], [], [])[0]:
        read_key_fwd(keys)
    return child.wait()


def navigate_and_infer(rounds, log):
    print("\n[1/4] 收臂 → 导航 pick_1 → 预抓取姿态，同时加载并预热模型", flush=True)
    gate, worker = socket.socketpair()
    fd = worker.fileno()
    model_args = (
        "inference/run_s1_loop_traj.py",
        "--ckpt", "/home/galbot/model_weights/1220_030000/pretrained_model",
        "--prompt", "Pick up the sheet metal part from the rack with both grippers.",
        "--rounds", str(rounds), "--skip-frames", "--execution-horizon", "10",
        "--grip", "--dump-frames", "--skip-warm", "--filter-alpha", "0.1",
        "--no-tail-home", "--exec", "--log-file", log, "--wait-nav-fd", str(fd),
    )
    # 姿态编排预启：SDK init 的 3-4s 冷启动与推理并行，q 停推理后放行
    # b"G"，保持线程毫秒级续上（pose_prep --gate-fd 同款握手）。
    prep_gate, prep_worker = socket.socketpair()
    prep_fd = prep_worker.fileno()
    with gate, worker, prep_gate, prep_worker, \
            start_step("mission/pick_nav_seq.py", "--no-col", "--yes") as nav, \
            start_step(*model_args, pass_fds=(fd,)) as inference, \
            start_step("pose/pose_prep.py", "--gate-fd", str(prep_fd),
                       pass_fds=(prep_fd,)) as prep:
        worker.close()
        prep_worker.close()
        nav_proc, nav_keys = nav
        model_proc, model_keys = inference
        prep_proc, prep_keys = prep
        # 独立套接字与终端输入分开。R 表示模型已预热，G 表示导航成功、允许接管。
        pending = {nav_keys, gate}
        while pending:
            ready = select.select([*pending, model_keys, prep_keys, sys.stdin],
                                  [], [])[0]
            if sys.stdin in ready:
                read_key(nav_proc, model_proc, prep_proc)  # 等待期只响应中止。
            if model_keys in ready:
                check_exit(model_proc)
                raise SystemExit("推理进程提前退出，流程中止。")
            if prep_keys in ready:
                check_exit(prep_proc)
                raise SystemExit("姿态编排进程提前退出，流程中止。")
            if nav_keys in ready:
                check_exit(nav_proc)
                pending.remove(nav_keys)
                print("[导航] 已到达 pick_1，预抓取姿态完成。", flush=True)
            if gate in ready:
                if gate.recv(1) != b"R":
                    raise SystemExit("模型预热未完成，流程中止。")
                pending.remove(gate)
                print("[模型] 预热完成。", flush=True)

        print(f"\n[2/4] 重新取图，准备推理 {rounds} 轮，结束后不归位。"
              "夹稳钣金件后随时按 q 手动停止，转入姿态编排；请等下方提示再按回车。",
              flush=True)
        gate.sendall(b"G")
        rc = interact_manual_stop(*inference)
        if rc == 2:
            # QuitWatcher 的 q 退出码：人工判定件已夹稳，提前收工。
            print("\n[推理] 手动停止（q）—— 假定钣金件已被双爪夹住。",
                  flush=True)
        elif rc:
            raise SystemExit(f"推理退出码 {rc}，流程中止。")
        else:
            check_inference(log, rounds)

        # [3/4] 放行预热的姿态编排（pose_prep SDK 已就绪，在门上等着）。
        print("\n[3/4] 放行姿态编排：请确认双爪已抓稳工件再回车（链首确认）。",
              flush=True)
        prep_gate.sendall(b"G")
        interact(prep_proc, prep_keys)


def check_inference(log, rounds):
    # 原推理程序在护栏停机时也可能返回 0，须核对本次汇总。
    # 12-20：现役 run_s1_loop_traj.py 尚未输出这些汇总串（同事的契约），
    # 缺失时降级为警告不中止——待推理线加退出汇总打印后恢复严格。
    text = log.read_text(encoding="utf-8")
    summary = re.search(r"^== 汇总（(\d+) 块 /", text, re.MULTILINE)
    if not summary:
        print(f"⚠ 推理日志未见退出汇总（推理线待加汇总打印），跳过严格校验：{log}")
        return
    if "最终偏离起始位:" not in text or "SDK 关闭中..." not in text:
        raise SystemExit(f"推理汇总不完整，流程中止。请检查 {log}")
    if "护栏触发过" in text or "收尾冲账下发非 SUCCESS" in text:
        raise SystemExit(f"推理异常停止或末批下发失败，流程中止。请检查 {log}")
    if int(summary[1]) != rounds:
        raise SystemExit(f"推理实际 {summary[1]} 轮，要求 {rounds} 轮，流程中止。")


def run_flow(rounds):
    print("按 q 或 Ctrl+C 中止流程（推理阶段按 q = 手动停止转下一步）。"
          "第一步已关闭导航碰撞检查。", flush=True)
    log = HOLY / "logs" / f"loop_traj_{datetime.now():%Y%m%d_%H%M%S_%f}.log"
    navigate_and_infer(rounds, log)      # [1/4]+[2/4]+[3/4]，姿态编排已预启

    print("\n夹爪保持线程已结束。请确认工件夹持稳定、后方无遮挡，回车倒车，q 中止。",
          flush=True)
    while read_key() not in (b"\r", b"\n"):
        pass
    run_step("[4/4] 底盘后退 20 cm，速度上限 0.15 m/s",
             "nav/pns_move_relative.py", "-0.20", "--omni", "--speed", "0.15",
             "--no-col")
    print("\n场景一四步流程完成。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=200, help="推理轮数，默认 200")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds 必须为正整数")
    if not sys.stdin.isatty():
        parser.error("请在交互式终端中运行，需要三次回车确认")

    settings = termios.tcgetattr(sys.stdin)
    try:
        tty.setcbreak(sys.stdin)
        run_flow(args.rounds)
    except KeyboardInterrupt:
        print("\n流程已中止，不再启动后续步骤。", file=sys.stderr)
        sys.exit(130)
    except OSError as exc:
        sys.exit(f"流程中止。{exc}")
    finally:
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, settings)


if __name__ == "__main__":
    main()
