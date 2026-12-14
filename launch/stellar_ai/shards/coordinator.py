"""Place and synchronize one real-node miniapp shard supervisor on each host using native Dragon."""
from __future__ import annotations

import json
import multiprocessing as mp
import os
from pathlib import Path
from queue import Empty
import socket
import subprocess
import sys
import time

import dragon
from dragon.infrastructure.policy import Policy
from dragon.native.machine import Node, System
from dragon.native.process import Process
from dragon.native.queue import Queue


def notify(queue, event, host, **details):
    queue.put(dict(event=event, host=host, pid=os.getpid(), unix=time.time(), **details))


def worker(target, run, command, start_gate, events):
    actual = socket.gethostname().split(".")[0]
    result = 1
    try:
        if actual != target:
            raise ValueError(f"Dragon placed {target} supervisor on {actual}")
        plan = json.loads((Path(run) / "dev-plan.json").read_text())
        assigned = plan["nodes"][actual]["cpus"]
        os.sched_setaffinity(0, assigned)
        cpus = sorted(os.sched_getaffinity(0))
        notify(events, "ready", target, machine=actual, cpus=cpus)
        if start_gate.get(timeout=180) != "launch":
            raise RuntimeError("No Dragon launch command")
        # Local app processes use the independent local runtime; Dragon owns the remote supervisor.
        # Remove runtime process descriptors before launching the independent Python environment.
        env = {k: v for k, v in os.environ.items() if not k.startswith("DRAGON_")}
        with (Path(run) / ("step-" + target + ".log")).open("a", buffering=1) as output:
            print("Dragon supervisor launching", command, "--host", target, file=output, flush=True)
            proc = subprocess.Popen([*command, "--host", target], env=env, stdout=output, stderr=output)
            notify(events, "launched", target, child=proc.pid)
            result = proc.wait()
    except Exception as e:
        notify(events, "error", target, machine=actual, cause=repr(e))
    finally:
        notify(events, "finished", target, rc=result)
        start_gate.close()
        events.close()
    if result:
        raise SystemExit(result)


def main(run, host_list, command):
    mp.set_start_method("dragon")
    hosts = host_list.split(",")
    available = {Node(uid).hostname.split(".")[0]: Node(uid).hostname for uid in System().nodes}
    if sorted(available) != sorted(hosts) or len(set(hosts)) != len(hosts):
        raise RuntimeError(f"allocation {hosts} differs from Dragon {available}")
    out = Path(run)
    stop = out / "stop-shards"
    events = Queue(maxsize=max(256, len(hosts) * 8), block_size=8192)
    gates = {}
    procs = {}
    finished = {}
    ready = set()
    launched = set()
    deadline = float(command[command.index("--deadline") + 1]) or float("inf")
    grace = json.loads((out / "dev-plan.json").read_text())["grace"]
    start_by = min(time.time() + 150, deadline)
    try:
        for host in hosts:
            gates[host] = Queue(maxsize=2, block_size=4096)
            policy = Policy(placement=Policy.Placement.HOST_NAME, host_name=available[host])
            p = Process(target=worker, args=(host, run, command, gates[host], events), policy=policy)
            p.start()
            procs[host] = p
        released = False
        with (out / "dragon-placement.jsonl").open("a", buffering=1) as audit:
            while len(finished) != len(hosts):
                now = time.time()
                if not released and (now > start_by or stop.exists()):
                    raise RuntimeError(f"Dragon start rendezvous expired; ready {sorted(ready)}")
                if now > deadline + grace + 30:
                    raise RuntimeError(f"Missing final Dragon receipts from {sorted(set(hosts) - finished.keys())}")
                try:
                    item = events.get(timeout=1)
                except Empty:
                    continue
                audit.write(json.dumps(item) + "\n")
                host = item["host"]
                if host not in procs:
                    raise RuntimeError(f"Unexpected receipt from {host}")
                if item["event"] == "ready":
                    ready.add(host)
                elif item["event"] == "launched":
                    launched.add(host)
                elif item["event"] == "error":
                    raise RuntimeError(f"{host}: {item['cause']}")
                elif item["event"] == "finished":
                    finished[host] = item["rc"]
                if not released and len(ready) == len(hosts):
                    for gate in gates.values():
                        gate.put("launch")
                    audit.write(json.dumps(dict(event="release", unix=time.time(), hosts=hosts)) + "\n")
                    released = True
        good = launched == set(hosts) and all(rc == 0 for rc in finished.values())
        return 0 if good else 1
    finally:
        if len(finished) != len(hosts):
            stop.touch()
            for host, gate in gates.items():
                if host in ready and host not in launched:
                    try:
                        gate.put("stop", block=False)
                    except Exception:
                        pass
        end = time.monotonic() + 12
        for p in procs.values():
            if p.join(timeout=max(0.1, end-time.monotonic())) is None:
                p.terminate()
        for q in [*gates.values(), events]:
            q.close()


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1], sys.argv[2], sys.argv[3:]))
