"""Run one independent single-node Dragon launcher on the current host."""
from __future__ import annotations

import argparse
import collections
import json
import os
from pathlib import Path
import re
import resource
import signal
import socket
import subprocess as sp
import sys
import threading
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]

HOST = socket.gethostname().split(".")[0]
STOP = threading.Event()
STOP_SIGNAL: list[int] = []
CRASH_RE = re.compile(r"Abnormal Exit detected|bringing down Dragon|Critical process exited")
REQUESTED = ("signal", "stop file", "phase time limit")   # stops asked for (not a crash, memory, or a hang)
SECRET_PARTS = ("TOKEN", "SECRET", "PASSWORD", "PASSWD", "API_KEY", "CREDENTIAL")
SECRET_PREFIXES = ("SSH_", "AWS_", "OPENAI_", "GITHUB_", "GH_")
DROP_NAMES = ("PYTHONPATH", "PYTHONHOME", "DRAGON_PATCH_TORCH", "XDG_SESSION_ID")


def write_json(path: Path, data) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True, default=str) + "\n")
    tmp.replace(path)


def kill_group(pgid: int, sig) -> None:
    try:
        os.killpg(pgid, sig)
    except (ProcessLookupError, PermissionError):
        pass


def mem_available_gib() -> float:
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / (1024 ** 2)
    except OSError:
        pass
    return float("inf")


def shm_count() -> int | None:
    """Entries of /dev/shm owned by this uid (names counted only; nothing is deleted)."""
    uid, n = os.getuid(), 0
    try:
        with os.scandir("/dev/shm") as it:
            for e in it:
                try:
                    n += e.stat(follow_symlinks=False).st_uid == uid
                except OSError:
                    pass
    except OSError:
        return None
    return n


class Console:
    """The launcher's stdout+stderr, one line at a time with a unix-time prefix, plus
    the time Dragon's crash strings were first seen and the last 30 lines."""

    def __init__(self, output: Path):
        self.output, self.crash_at, self.crash_line = output, None, None
        self.tail = collections.deque(maxlen=30)

    def stamp_output(self, pipe) -> None:
        with pipe, self.output.open("w", buffering=1) as log:
            for line in pipe:
                log.write(f"{time.time():.3f} {line}")
                self.tail.append(line.rstrip("\n"))
                if self.crash_at is None and CRASH_RE.search(line):
                    self.crash_at, self.crash_line = time.time(), line.strip()[:400]


def child_env(a, marker: str) -> dict:
    env = {}
    for k, v in os.environ.items():
        u = k.upper()
        if any(p in u for p in SECRET_PARTS) or u.startswith(SECRET_PREFIXES) or u in DROP_NAMES \
                or u.endswith("_PROXY"):   # proxies (NO_PROXY is set again below)
            continue
        env[k] = v
    no_proxy = ",".join(["localhost", "127.0.0.1", *a.hosts])
    path = f"{a.venv}/bin:{env.get('PATH', '/usr/bin:/bin')}"
    env.update(VIRTUAL_ENV=str(a.venv), PATH=path, PYTHONUNBUFFERED="1", PYTHONNOUSERSITE="1",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TMPDIR=str(a.node_tmp),
               CUDA_MPS_PIPE_DIRECTORY=str(a.node_tmp / "mps/pipe"), CUDA_MPS_LOG_DIRECTORY=str(a.node_tmp / "mps/log"),
               CUDA_VISIBLE_DEVICES=a.visible_list, PYTHONPATH=str(ROOT / "src"),
               DRAGON_DEFAULT_SEG_SZ=env.get("DRAGON_DEFAULT_SEG_SZ", str(64 * 1024 ** 3)),
               NO_PROXY=no_proxy, no_proxy=no_proxy, FUSION_PN_LAUNCH=marker)
    return env


def build_command(plan, host, node):
    cmd = [str(Path(plan["venv"]) / "bin/python"), "-m", "dragon", "-s",
           "-l", "dragon_file=INFO", "-l", "actor_file=INFO",
           str(ROOT / "src/fusion_miniapp/layer_autonmi.py"), "--preset", plan["preset"]]
    for knob in plan["knobs"]:
        cmd += ["--knobs", knob]
    for key in ("stagger_batch", "stagger_interval"):
        if plan[key] is not None:
            cmd += ["--" + key.replace("_", "-"), str(plan[key])]
    return cmd + ["--agents", str(plan["campaigns"]), "--slice", plan["per_node"][host]["slice"],
                  "--populations", str(plan["populations_per_node"]), "--workers", str(plan["workers_per_population"]),
                  "--sim", "real", "--llm", "openai", "--endpoints-file", str(node / "fleet/endpoints"),
                  "--api-key-file", str(Path(plan["job"]) / "fleet/api-key"), "--model-wait", "300",
                  "--runtime", "dragon", "--out", str(node / "run")]


def head_pid(out: Path, marker: str) -> int | None:
    """Application head (out/head.pid) if that process is still the layer of THIS launch."""
    try:
        pid = int((out / "head.pid").read_text().strip())
        proc = Path(f"/proc/{pid}")
        if proc.stat().st_uid != os.getuid() or f"FUSION_PN_LAUNCH={marker}".encode() not in (
                proc / "environ").read_bytes().split(b"\0"):
            return None
        cmdline = (proc / "cmdline").read_bytes().split(b"\0")
    except (OSError, ValueError):
        return None
    return pid if pid > 1 and any(x.endswith(b"layer_autonmi.py") for x in cmdline) and os.fsencode(out) in cmdline else None


def run(a, node: Path, cmd: list[str], env: dict, status: dict) -> dict:
    statusfile, out, record = node / "status.json", node / "run", node / "run/run_record.json"
    status.update(shm_entries_before=shm_count(), start_epoch_s=time.time())
    write_json(statusfile, status)
    console = Console(node / "console.log")
    # A process group lets Dragon setpgid() itself. Creating a new session would prevent that.
    p = sp.Popen(cmd, stdin=sp.DEVNULL, stdout=sp.PIPE, stderr=sp.STDOUT, text=True, errors="replace",
                 env=env, cwd=node / "work", process_group=0)
    sid = p.pid
    status["launcher_pid"] = p.pid
    write_json(statusfile, status)
    logthread = threading.Thread(target=console.stamp_output, args=(p.stdout,), daemon=True)
    logthread.start()
    stop_t = grace_int_t = hang_t = None
    head_signalled = False
    last_write = 0.0
    while p.poll() is None:
        now = time.time()
        changed = False
        if "head_pid_at" not in status and (out / "head.pid").exists():
            status["head_pid_at"] = now
            try:
                status["head_pid"] = int((out / "head.pid").read_text().strip())
            except (OSError, ValueError):
                pass
            changed = True
        if "record_at" not in status and record.exists():
            status["record_at"] = now
            changed = True
        if stop_t is None:
            reason = None
            if STOP.is_set():
                reason = "signal"
            elif (a.run / "stop-pernode").exists():
                reason = "stop file"
            elif a.deadline and now >= a.deadline:
                reason = "phase time limit"
            elif mem_available_gib() < a.min_mem_gib:
                reason = "low node memory"
            elif console.crash_at is not None and "record_at" not in status and now - console.crash_at >= 45:
                reason = "dragon abnormal exit"
                status["crash_line"] = console.crash_line
            if reason:
                stop_t = now
                status.update(stop_reason=reason, stop_epoch_s=now, stop_mem_available_gib=mem_available_gib())
                if STOP_SIGNAL:
                    status["stop_signal"] = STOP_SIGNAL[0]
                pid = head_pid(out, a.marker)
                if pid:
                    try:
                        os.kill(pid, signal.SIGTERM)   # the head only: it writes its interrupted record (exit 143)
                        head_signalled = True
                        status["stop_action"] = f"SIGTERM to the head {pid}"
                    except OSError as exc:
                        status["stop_action"] = f"SIGTERM to the head {pid} failed: {exc}"
                if not head_signalled:
                    kill_group(sid, signal.SIGINT)
                    status["stop_action"] = status.get("stop_action", "no live head") + "; SIGINT to the launcher's group"
                changed = True
        else:
            if not head_signalled and grace_int_t is None:
                pid = head_pid(out, a.marker)   # a head that wrote its PID after the stop still gets its SIGTERM
                if pid:
                    try:
                        os.kill(pid, signal.SIGTERM)
                        head_signalled = True
                        status["late_head_sigterm_epoch_s"] = now
                        changed = True
                    except OSError:
                        pass
            if grace_int_t is None and now - stop_t >= a.grace:
                grace_int_t = now
                status["grace_sigint_epoch_s"] = now
                kill_group(sid, signal.SIGINT)
                changed = True
            elif grace_int_t is not None and now - grace_int_t >= 10 and "grace_sigkill_epoch_s" not in status:
                status["grace_sigkill_epoch_s"] = now
                status["killed_after_grace"] = True
                kill_group(sid, signal.SIGKILL)
                changed = True
        if "record_at" in status and hang_t is None and now - status["record_at"] >= 120:
            hang_t = now
            status.update(teardown_hang=True, teardown_hang_epoch_s=now)
            kill_group(sid, signal.SIGINT)
            changed = True
        elif hang_t is not None and now - hang_t >= 15 and "teardown_hang_sigkill_epoch_s" not in status:
            status["teardown_hang_sigkill_epoch_s"] = now
            kill_group(sid, signal.SIGKILL)
            changed = True
        if changed or now - last_write >= 30:
            status["t"] = now
            write_json(statusfile, status)
            last_write = now
        time.sleep(0.5)
    status.update(end_epoch_s=time.time(), exit_code=p.returncode)
    kill_group(sid, signal.SIGTERM)   # nothing of this launch may outlive it
    logthread.join(3)
    if logthread.is_alive():
        kill_group(sid, signal.SIGKILL)
        logthread.join(2)
    status["console_crash_seen"] = console.crash_at is not None
    if console.crash_at is not None:
        status.update(crash_epoch_s=console.crash_at, crash_line=console.crash_line)
    if not record.is_file():
        record = out / "run_record.partial.json"
    if record.is_file():
        try:
            rec = json.loads(record.read_text())
            status["record_status"] = rec.get("status")
            status["wall_seconds"] = rec.get("wall_seconds")
            status["counts"] = rec.get("counts")
        except (OSError, ValueError) as exc:
            status["record_error"] = str(exc)
    else:
        status["console_tail"] = list(console.tail)
    status["shm_entries_after"] = shm_count()
    status["t"] = time.time()
    write_json(statusfile, status)
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    root = parser.parse_args().run
    plan = json.loads((root / "pernode-plan.json").read_text())
    if HOST not in plan["hosts"]:
        raise RuntimeError(f"unexpected launch host {HOST}")
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, lambda number, _: (STOP_SIGNAL.append(number), STOP.set()))
    node = root / "out" / HOST
    node.mkdir(parents=True)
    try:
        info = plan["per_node"][HOST]
        marker = f"{HOST}-{os.getpid()}-{time.time_ns()}"
        a = SimpleNamespace(run=root, venv=Path(plan["venv"]), node_tmp=Path(plan["node_tmp"]),
                            visible_list=",".join(info["visible_devices"]), hosts=plan["hosts"],
                            grace=plan["grace"], deadline=plan["deadline"], min_mem_gib=plan["min_mem_gib"],
                            marker=marker)
        if not (a.node_tmp / "mps/pipe").is_dir():
            raise RuntimeError("missing local MPS pipe directory")
        if not set(info["cpus"]) <= os.sched_getaffinity(0):
            raise RuntimeError("launch step cannot use assigned CPUs")
        hard = resource.getrlimit(resource.RLIMIT_NOFILE)[1]
        resource.setrlimit(resource.RLIMIT_NOFILE, (hard, hard))
        # Only the endpoint manifest belongs in this directory. The application archives its siblings.
        (node / "fleet").mkdir()
        (node / "fleet/endpoints").write_text("\n".join(info["endpoints"]) + "\n")
        (node / "work").mkdir()
        cmd = build_command(plan, HOST, node)
        status = dict(host=HOST, command=cmd, first_campaign_expected=info["first"], campaign_count=info["count"],
                      endpoints=info["endpoints"], visible_devices=info["visible_devices"], slice=info["slice"])
        if STOP.is_set() or (root / "stop-pernode").exists() or (a.deadline and time.time() >= a.deadline):
            write_json(node / "status.json", dict(status, not_started=True))
            return 1
        status = run(a, node, cmd, child_env(a, marker), status)
    except Exception as exc:
        write_json(node / "failed.json", {"error": f"{type(exc).__name__}: {exc}"})
        raise
    if status.get("record_status") == "interrupted" and status.get("stop_reason") in REQUESTED:
        return 0
    return 0 if status.get("record_status") == "pass" and status["exit_code"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
