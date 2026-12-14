"""Run a separate local AUTONMI application per GPU on one physical host."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import resource
import signal
import socket
import subprocess
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[3]
STOP = threading.Event()


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def stop_group(proc, sig):
    try:
        os.killpg(proc.pid, sig)
    except ProcessLookupError:
        pass


def mem_available_gib():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / (1024 ** 2)
    return float("inf")


def stamp_output(pipe, output):
    with pipe, output.open("w", buffering=1) as log:
        for line in pipe:
            log.write(f"{time.time():.3f} {line}")


def app_command(plan, item, directory):
    venv = Path(plan["venv"])
    cmd = ["taskset", "-c", ",".join(map(str, item["cpus"])), str(venv / "bin/python"),
           "-m", "fusion_miniapp.layer_autonmi", "--runtime", "local", "--preset", "hundredk"]
    for knob in plan["knobs"]:
        cmd += ["--knobs", knob]
    cmd += ["--workers", str(plan["workers_per_population"]), "--sim", "real", "--llm", "openai",
            "--endpoints-file", str(directory / "endpoint"), "--api-key-file", str(Path(plan["job"]) / "fleet/api-key"),
            "--model-wait", "60", "--knobs", str(directory / "offset.yaml"),
            "--agents", str(item["campaign_count"]), "--populations", str(plan["populations_per_shard"])]
    if plan["stagger_batch"] is not None:
        cmd += ["--stagger-batch", str(plan["stagger_batch"])]
    if plan["stagger_interval"] is not None:
        cmd += ["--stagger-interval", str(plan["stagger_interval"])]
    return cmd + ["--out", str(directory / "run")]


def shard(run, plan, item, deadline):
    directory = run / "out" / item["host"] / f"shard-{item['index']}"
    directory.mkdir(parents=True)
    (directory / "offset.yaml").write_text(f"agents:\n  first: {item['first_campaign']}\n")
    (directory / "endpoint").write_text(item["endpoint"] + "\n")
    node_tmp, venv = Path(plan["node_tmp"]), plan["venv"]
    cmd = app_command(plan, item, directory)
    env = {k: v for k, v in os.environ.items()
           if k.lower() not in ("http_proxy", "https_proxy", "all_proxy", "pythonhome")
           and not k.startswith("DRAGON_")}
    no_proxy = ",".join(["localhost", "127.0.0.1", *plan["hosts"]])
    env.update(VIRTUAL_ENV=venv, PATH=f"{venv}/bin:{env['PATH']}", PYTHONPATH=str(ROOT / "src"),
               PYTHONUNBUFFERED="1", PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", no_proxy=no_proxy, NO_PROXY=no_proxy,
               CUDA_VISIBLE_DEVICES=item["visible_gpu"], CUDA_MPS_PIPE_DIRECTORY=str(node_tmp / "mps/pipe"),
               CUDA_MPS_LOG_DIRECTORY=str(node_tmp / "mps/log"))
    status = dict(item, start_epoch_s=time.time(), command=cmd)
    statusfile = directory / "status.json"
    write_json(statusfile, status)
    with tempfile.TemporaryDirectory(dir=node_tmp, prefix=f"shard-{item['index']}-") as tmp:
        env["TMPDIR"] = tmp
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
                              env=env, cwd=directory, start_new_session=True) as proc:
            logthread = threading.Thread(target=stamp_output, args=(proc.stdout, directory / "campaign.log"), daemon=True)
            logthread.start()
            signalled = None
            while proc.poll() is None:
                if signalled is None:
                    reason = None
                    if STOP.is_set():
                        reason = "signal"
                    elif (run / "stop-shards").exists():
                        reason = "stop file"
                    elif deadline and time.time() >= deadline:
                        reason = "phase time limit"
                    elif mem_available_gib() < plan["min_mem_gib"]:
                        reason = "low node memory"
                        (run / "stop-shards").touch()
                    if reason:
                        status.update(stop_reason=reason, stop_epoch_s=time.time())
                        write_json(statusfile, status)
                        signalled = time.monotonic()
                        proc.terminate()  # Only the head. It writes an interrupted record before exiting.
                elif time.monotonic() - signalled > plan["grace"]:
                    status["killed_after_grace"] = True
                    stop_group(proc, signal.SIGKILL)
                time.sleep(0.5)
            stop_group(proc, signal.SIGTERM)
            logthread.join(5)
            if logthread.is_alive():
                stop_group(proc, signal.SIGKILL)
                logthread.join(2)
            status.update(end_epoch_s=time.time(), exit_code=proc.returncode)
    record = directory / "run/run_record.json"
    try:
        status["record_status"] = json.loads(record.read_text()).get("status")
    except (OSError, ValueError) as exc:
        status["record_error"] = str(exc)
    write_json(statusfile, status)
    return status


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--deadline", type=float, required=True)
    p.add_argument("--host", help="expected placement from Dragon")
    args = p.parse_args()
    host = socket.gethostname().split(".")[0]
    plan = json.loads((args.run / "dev-plan.json").read_text())
    if host not in plan["hosts"] or (args.host and host != args.host):
        raise RuntimeError(f"unexpected launch host {host}")
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, lambda *_: STOP.set())
    limit = resource.getrlimit(resource.RLIMIT_NOFILE)[1]
    resource.setrlimit(resource.RLIMIT_NOFILE, (limit, limit))
    if (args.run / "stop-shards").exists() or (args.deadline and time.time() >= args.deadline):
        return 1
    if not (Path(plan["node_tmp"]) / "mps/pipe").is_dir():
        raise RuntimeError(f"{host}: missing MPS pipe directory")
    local = [item for item in plan["assignments"] if item["host"] == host]
    if not all(set(item["cpus"]) <= os.sched_getaffinity(0) for item in local):
        raise RuntimeError(f"{host}: launch step cannot use the assigned CPUs")
    with ThreadPoolExecutor(max_workers=len(local)) as executor:
        futures = [executor.submit(shard, args.run, plan, item, args.deadline) for item in local]
        results = [f.result() for f in futures]
    ok = all(s["exit_code"] == 0 and s.get("record_status") == "pass" or
             s["exit_code"] == 143 and s.get("record_status") == "interrupted" and s.get("stop_reason")
             for s in results)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
