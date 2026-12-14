#!/usr/bin/env python3
"""Run one fleet helper plus best-effort node-local instrumentation inside its Slurm step."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener

HOST = socket.gethostname().split(".")[0]
HERE = Path(__file__).resolve().parent
INTERVAL = 60


def write_json(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    if path.suffix == ".gz":
        with gzip.open(tmp, "wt", compresslevel=2) as f:
            json.dump(data, f, separators=(",", ":"))
    else:
        tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def capture(command):
    try:
        p = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=6)
        return dict(command=command, rc=p.returncode, output=p.stdout[:49152])
    except (OSError, subprocess.SubprocessError) as e:
        return dict(command=command, error=str(e))


def sample_clock(out):
    start = time.time()
    reading = capture(["chronyc", "-n", "tracking"])
    with (out / "clock.jsonl").open("a") as clock_log:
        clock_log.write(json.dumps(dict(unix=start, finished=time.time(), **reading)) + "\n")


def http(url, key=None):
    start = time.time()
    req = Request(url, headers={"Authorization": "Bearer " + key} if key else {})
    try:
        with build_opener(ProxyHandler({})).open(req, timeout=3) as response:
            raw = response.read()
            return dict(start=start, end=time.time(), status=response.status), raw.decode("utf8", "replace")
    except Exception as e:
        return dict(start=start, end=time.time(), error=type(e).__name__ + ": " + str(e)), ""


def health_matrix(out, urls, ready, gone):
    # Spread requests across destinations and keep failures from delaying regular GPU scrapes.
    own = next((i for i, u in enumerate(urls) if urlsplit(u).hostname == HOST), 0)
    ordered = urls[own:] + urls[:own]
    hosts = {urlsplit(u).hostname for u in urls}
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda url: http(url + "/health")[0], ordered))
    write_json(out / "health-matrix.json", dict(source=HOST, ready_hosts=sorted(ready),
               failed_hosts=sorted(gone), missing_ready_marker=sorted(hosts - ready - gone),
               endpoints=dict(zip(ordered, results))))


def observe(job, out, deadline):
    commands = [
        ["chronyc", "tracking"], ["lscpu"],
        ["nvidia-smi", "topo", "-m"],
        ["nvidia-smi", "--query-gpu=index,uuid,pci.bus_id,name,driver_version,memory.total,power.limit",
         "--format=csv"],
    ]
    network_settings = {}
    for name in ("net/core/somaxconn", "net/ipv4/tcp_max_syn_backlog", "net/ipv4/ip_local_port_range"):
        try:
            network_settings[name] = (Path("/proc/sys") / name).read_text().strip()
        except OSError as e:
            network_settings[name] = str(e)
    write_json(out / "inventory.json", dict(host=HOST, unix=time.time(), clock_ticks=os.sysconf("SC_CLK_TCK"),
               kernel=os.uname().release, cpus=sorted(os.sched_getaffinity(0)), network=network_settings,
               commands=[capture(c) for c in commands]))
    sample_clock(out)
    local = job / "nodes" / HOST
    while not (local / "ready").exists():
        if (job / "stop-fleet").exists() or time.time() >= deadline:
            return
        time.sleep(2)
    local_urls = (local / "fleet/endpoints").read_text().split()
    key = (job / "fleet/api-key").read_text().strip()
    (out / "metrics").mkdir(exist_ok=True)
    matrix_worker = None
    next_sample = 0.
    next_clock = time.monotonic() + 300
    while time.time() < deadline and not (job / "stop-fleet").exists():
        if time.monotonic() >= next_clock:
            sample_clock(out)
            next_clock = time.monotonic() + 300
        if time.monotonic() >= next_sample:
            first = time.time()
            with ThreadPoolExecutor(max_workers=8) as pool:
                replies = list(pool.map(lambda url: http(url + "/metrics", key), local_urls))
            write_json(out / "metrics" / f"{int(first)}.json.gz", dict(t=first, t_end=time.time(),
                       metrics={u: raw if "status" in status else "ERROR " + status["error"]
                                for u, (status, raw) in zip(local_urls, replies)},
                       scrape={u: status for u, (status, raw) in zip(local_urls, replies)}))
            next_sample = time.monotonic() + INTERVAL
        # The phased controller learns global readiness after nodes start. Collect local
        # metrics immediately, even while it is still constructing the active endpoint list.
        urls = []
        if not (out / "health-matrix.json").is_file() and not (matrix_worker and matrix_worker.is_alive()):
            for name in ("endpoints-allocated", "endpoints"):
                try:
                    urls = (job / "fleet" / name).read_text().split()
                except OSError:
                    continue
                if urls:
                    break
        hosts = {urlsplit(url).hostname for url in urls}
        ready = {h for h in hosts if h and (job / "nodes" / h / "ready").is_file()}
        gone = {h for h in hosts if h and any((job / "nodes" / h / marker).exists()
                                               for marker in ("stopped", "failed"))}
        # Once the controller selects a healthy fleet, even a node that never wrote
        # a marker should have an independently measured physical reachability result.
        selected = job / "hosts-healthy.txt"
        if urls and (ready | gone == hosts or (selected.is_file() and selected.stat().st_size)):
            matrix_worker = threading.Thread(target=health_matrix, args=(out, urls, ready, gone), daemon=True)
            matrix_worker.start()
        time.sleep(3)


def run(server_script, job, gpus):
    # Start serving even when supplementary diagnostics encounter a configuration or filesystem error.
    server = None
    pending_signal = None

    def forward(sig, _frame):
        nonlocal pending_signal
        pending_signal = sig
        if server and server.poll() is None:
            server.send_signal(sig)

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, forward)
    server = subprocess.Popen([sys.executable, str(server_script), str(job), str(gpus)])
    if pending_signal:
        server.send_signal(pending_signal)
    out = job / "observers" / HOST
    sidecars = {}
    starts = {}
    try:
        try:
            # These children follow the live server below. Allow for an operator extending
            # a short allocation after launch; a stale initial Slurm end must not cut off data.
            deadline = int(time.time() + 2 * 86400)
            out.mkdir(parents=True, exist_ok=True)
            commands = {
                "metrics": [sys.executable, __file__, "--collect", str(job), str(out), str(deadline)],
            }
            if (job / "decode-events").exists():
                commands["clock"] = [sys.executable, str(HERE / "decode/clockprobe.py"), str(job)]
            with (out / "sidecar.log").open("a", buffering=1) as fd:
                while server.poll() is None:
                    now = time.time()
                    if now < deadline and not (job / "stop-fleet").exists():
                        for label, command in commands.items():
                            old = sidecars.get(label)
                            if old and (old.poll() is None or now - starts[label] < 60):
                                continue
                            starts[label] = now
                            if old:
                                print(now, label, "restart after exit", old.returncode, file=fd)
                            try:
                                sidecars[label] = subprocess.Popen(command, stdout=fd, stderr=fd,
                                                                    stdin=subprocess.DEVNULL)
                            except OSError as e:
                                print(now, label, str(e), file=fd)
                    try:
                        server.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        pass
        except Exception as e:
            print(f"{HOST} supplemental telemetry: {e}", file=sys.stderr, flush=True)
        status = server.wait()
        return status if status >= 0 else 128 - status
    finally:
        for p in sidecars.values():
            if p.poll() is None:
                p.terminate()
        for p in sidecars.values():
            try:
                p.wait(timeout=3)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
        try:
            sample_clock(out)
            write_json(out / "exit.json", dict(t=time.time(), server=server.poll(),
                                              sidecars={k: p.returncode for k, p in sidecars.items()}))
        except OSError:
            pass


if __name__ == "__main__":
    if sys.argv[1] == "--collect":
        observe(Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]))
    else:
        raise SystemExit(run(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])))
