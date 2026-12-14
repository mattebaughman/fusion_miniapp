"""Serve a node of the model fleet inside the allocation.

One vLLM server per GPU, then one MPS daemon after all local servers are healthy.
Monitor and restart failed servers, sample resources, stop when the controller
writes stop-fleet or signals the task.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import socket
import subprocess as sp
import sys
import threading
import time
import urllib.request

HERE = Path(__file__).resolve().parent
MODEL_ENV = HERE.parent / "stellar_ai_model.env"
BASE_PORT = 8100
HOST = socket.gethostname().split(".")[0]
STOP = threading.Event()
RESTARTS = 3

SCRIPT = r"""
set -eu
source "$1"
export TMPDIR="$2"
port="$3"
exec vllm serve "$AUTONMI_MODEL" --served-model-name "$AUTONMI_MODEL_NAME" \
  --host 0.0.0.0 --port "$port" --enable-auto-tool-choice \
  --tool-call-parser "$AUTONMI_TOOL_PARSER" --enable-prompt-tokens-details --enable-logging-iteration-details \
  --max-model-len 32768 $AUTONMI_VLLM_ARGS
"""


def write_json(path: Path, data) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def launch_logged(command, log: Path, env):
    with log.open("a") as f:
        return sp.Popen(command, env=env, stdout=f, stderr=sp.STDOUT, start_new_session=True)


def kill_group(proc, sig) -> None:
    try:
        os.killpg(proc.pid, sig)
    except ProcessLookupError:
        pass


def main() -> None:
    scratch = Path(os.environ["FUSION_SCRATCH"]).resolve()
    vllm_env = Path(os.environ.get("FUSION_VLLM_ENV", scratch / "envs/vllm")).resolve()
    job, gpus = Path(sys.argv[1]).resolve(), int(sys.argv[2])
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, lambda *_: STOP.set())
    node = job / "nodes" / HOST
    fleet = node / "fleet"
    fleet.mkdir(parents=True, exist_ok=False)
    cpus = sorted(os.sched_getaffinity(0))
    allocation_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    if allocation_devices is None:
        out = sp.check_output(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], text=True)
        visible = [line.strip() for line in out.splitlines()]
    else:
        visible = [entry.strip() for entry in allocation_devices.split(",")]
    if (gpus < 1 or len(visible) != gpus or len(set(visible)) != gpus or len(cpus) < 2 * gpus
            or not all(g.isdigit() or g.startswith(("GPU-", "MIG-")) for g in visible)):
        raise RuntimeError(f"{HOST}: need {gpus} GPUs and {2 * gpus} CPUs, have {visible} and {len(cpus)} CPUs")
    tmp = Path(os.environ["FUSION_NODE_TMP"])   # node-local, the same path on every node (the run's TMPDIR)
    tmp.mkdir(mode=0o700, exist_ok=False)
    for sub in ("mps/pipe", "mps/log", "vllm"):
        (tmp / sub).mkdir(parents=True, exist_ok=True)
    key = (job / "fleet/api-key").read_text().strip()
    endpoints = [f"http://{HOST}:{BASE_PORT + i}" for i in range(gpus)]
    (fleet / "endpoints").write_text("\n".join(endpoints) + "\n")
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "VIRTUAL_ENV")}
    env.update(FUSION_SCRATCH=str(scratch), FUSION_ENV=str(vllm_env), FUSION_VLLM_ENV=str(vllm_env),
               VIRTUAL_ENV=str(vllm_env), PYTHONNOUSERSITE="1")
    for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        env.pop(k, None)
    sampler_command = [sys.executable, str(HERE / "sample.py"), "--out", str(node / "resources.jsonl"),
                       "--endpoints", str(fleet / "endpoints"), "--api-key-file", str(job / "fleet/api-key"),
                       "--interval", "2"]
    sampler = launch_logged(sampler_command, node / "sampler.log", env)
    sampler_restarts = 0
    ready_marker = node / "ready"
    generations = [0] * gpus
    processes: list = [None] * gpus
    mps_env = {**env, "CUDA_MPS_PIPE_DIRECTORY": str(tmp / "mps/pipe"),
               "CUDA_MPS_LOG_DIRECTORY": str(tmp / "mps/log")}
    mps = False

    def start(i: int):
        cmd = ["taskset", "-c", ",".join(map(str, cpus[2 * i:2 * i + 2])), "bash", "-c", SCRIPT, "server",
               str(MODEL_ENV), str(tmp / "vllm"), str(BASE_PORT + i)]
        name = f"vllm-{i}.log" if generations[i] == 0 else f"vllm-{i}-restart-{generations[i]}.log"
        child = {**env, "CUDA_VISIBLE_DEVICES": visible[i], "VLLM_API_KEY": key}
        if (job / "decode-events").exists():
            child.update(PYTHONPATH=str(HERE / "decode"), FUSION_DECODE_DIR=str(node / "decode"),
                         FUSION_DECODE_GPU=str(i))
        return launch_logged(cmd, fleet / name, child)

    t0 = time.time()
    try:
        for i in range(gpus):
            if STOP.is_set() or (job / "stop-fleet").exists():
                return
            processes[i] = start(i)
            if i + 1 < gpus:
                STOP.wait(3)
        write_json(node / "hardware.json", {"host": HOST, "cpus": cpus, "visible_devices": visible,
                                            "server_pids": [p.pid for p in processes], "t0": t0,
                                            "gpu_inventory": sp.run(["nvidia-smi", "-L"], capture_output=True,
                                                                    text=True).stdout})
        ready: set[int] = set()
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        while not STOP.is_set() and not (job / "stop-fleet").exists():
            for i, proc in enumerate(processes):
                if proc.poll() is None:
                    continue
                ready_marker.unlink(missing_ok=True)
                ready.discard(i)
                if generations[i] >= RESTARTS:
                    raise RuntimeError(f"vLLM server {i} exited {generations[i] + 1} times; see {fleet}/vllm-{i}*.log")
                write_json(fleet / f"restart-{i}-{generations[i] + 1}.json", {"t": time.time(), "exit_code": proc.returncode})
                kill_group(proc, signal.SIGKILL)
                generations[i] += 1
                processes[i] = start(i)
            if sampler.poll() is not None:
                write_json(node / f"sampler-exit-{sampler_restarts}.json",
                           {"t": time.time(), "pid": sampler.pid, "exit_code": sampler.returncode})
                if sampler_restarts >= RESTARTS:
                    raise RuntimeError(f"resource sampler exited {sampler_restarts + 1} times; see {node}/sampler.log")
                sampler_restarts += 1
                sampler = launch_logged([*sampler_command, "--resume"], node / "sampler.log", env)
            for i in set(range(gpus)) - ready:
                try:
                    with opener.open(f"http://127.0.0.1:{BASE_PORT + i}/health", timeout=0.5) as res:
                        if res.status == 200:
                            ready.add(i)
                except OSError:
                    pass
            if len(ready) == gpus and not ready_marker.exists():
                if not mps:
                    with (node / "mps.log").open("a") as log:
                        try:
                            mps = sp.run(["nvidia-cuda-mps-control", "-d"], env=mps_env, stdout=log,
                                         stderr=sp.STDOUT, timeout=20).returncode == 0
                        except (OSError, sp.TimeoutExpired) as exc:
                            print(exc, file=log)
                    write_json(node / "mps-status.json", {"ready": mps, "t": time.time()})
                    if not mps:
                        raise RuntimeError(f"MPS startup failed on {HOST}; see {node}/mps.log")
                write_json(ready_marker, {"t": time.time(), "fleet_s": time.time() - t0, "restarts": generations})
            STOP.wait(1.5)
    finally:
        ready_marker.unlink(missing_ok=True)
        if mps:
            try:
                sp.run(["nvidia-cuda-mps-control"], input="quit\n", text=True, env=mps_env, timeout=10)
            except (OSError, sp.TimeoutExpired) as exc:
                print(f"MPS shutdown: {exc}", flush=True)
        live = [p for p in processes if p is not None]
        for p in live:
            kill_group(p, signal.SIGTERM)
        until = time.monotonic() + 15
        while time.monotonic() < until and any(p.poll() is None for p in live):
            time.sleep(0.3)
        for p in live:
            kill_group(p, signal.SIGKILL)
            p.wait()
        kill_group(sampler, signal.SIGTERM)
        try:
            sampler.wait(10)
        except sp.TimeoutExpired:
            kill_group(sampler, signal.SIGKILL)
            sampler.wait()
        write_json(node / "stopped", {"t": time.time(), "restarts": generations,
                                      "sampler_restarts": sampler_restarts})


if __name__ == "__main__":
    main()
