"""Start one vLLM fleet inside a Slurm job, run a miniapp layout, and collect its evidence."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import secrets
import signal
import socket
import subprocess
import sys
import threading
import time

from runtime_info import inventory as runtime_inventory

HERE = Path(__file__).resolve().parent


def commands(job, layout, options, hosts, gpus, cpus):
    if not hosts or len(set(hosts)) != len(hosts) or gpus < 1 or cpus < 3 * gpus:
        raise ValueError("need distinct allocation hosts, positive GPU count and at least three CPUs per GPU")
    if layout == "global" and gpus != 8:
        raise ValueError("the single-runtime profiles require eight GPUs per host")
    if any(arg.split("=")[0] in ("--job", "--out", "--node-tmp", "--dry-run", "--help", "-h") for arg in options):
        raise ValueError("use suite options before the layout, or call the individual launcher for its help")
    fleet = ["srun", "--overlap", f"--nodes={len(hosts)}", f"--ntasks={len(hosts)}", "--ntasks-per-node=1",
             f"--cpus-per-task={cpus}", f"--gres=gpu:{gpus}", "--cpu-bind=none", "--kill-on-bad-exit=1",
             "--wait=0", "--job-name=fusion-fleet", sys.executable, str(HERE / "observe_fleet.py"),
             str(HERE / "serve_node.py"), str(job), str(gpus)]
    out = job / "phases" / layout / "attempt1"
    if layout == "refill":
        app = [sys.executable, str(HERE / "refill/refill.py"), str(job), "--out", str(out),
               "--model", "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4"]
    elif layout == "global":
        app = [sys.executable, str(HERE / "global_runtime/single_runtime.py"), "run", str(job), str(out)]
    else:
        app = [sys.executable, str(HERE / layout / "run.py"), "--job", str(job), "--out", str(out)]
    return fleet, app + options


def inventory(job, hosts, gpus):
    """Publish the physical order only once every assigned node is ready."""
    if not all((job / "nodes" / host / "ready").is_file() for host in hosts):
        return False
    urls = []
    for host in hosts:
        node = job / "nodes" / host
        endpoints = (node / "fleet/endpoints").read_text().split()
        hw = json.loads((node / "hardware.json").read_text())
        if endpoints != [f"http://{host}:{8100+i}" for i in range(gpus)] or hw["host"] != host or len(
                set(hw["visible_devices"])) != gpus:
            raise ValueError(f"fleet or GPU inventory mismatch on {host}")
        urls.extend(endpoints)
    tmp = job / "fleet/endpoints.tmp"
    tmp.write_text("\n".join(urls) + "\n")
    tmp.replace(job / "fleet/endpoints")
    return True


def wait_or_stop(process, grace):
    try:
        return process.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        process.terminate()
        try:
            return process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            return process.wait()


def snapshot(job, phase, when):
    subprocess.run([sys.executable, str(HERE / "metrics_snap.py"), str(job / "fleet/endpoints"),
                    str(job / "fleet/api-key"), str(phase / "metrics")],
                   env=dict(os.environ, METRICS_SNAP_TAG="phase-" + when), check=True)


def run(args, hosts, fleet_cmd, app_cmd, stopped):
    job = args.job
    job.mkdir(mode=0o700, parents=True)
    (job / "fleet").mkdir()
    (job / "controller-runtime.json").write_text(json.dumps(runtime_inventory(), indent=2) + "\n")
    (job / "scontrol-job.txt").write_text(f"JobId={os.environ['SLURM_JOB_ID']}\n")
    scratch = f"/tmp/fusion-{os.environ['SLURM_JOB_ID']}-{secrets.token_hex(6)}"
    (job / "node-tmp.txt").write_text(scratch + "\n")
    phase = job / "phases" / args.layout
    phase.mkdir(parents=True)
    out = phase / "attempt1"
    decode = job / "decode"
    if args.decode_events:
        decode.mkdir()
        (job / "clocks").mkdir()
        (job / "controller.host").write_text(socket.gethostname().split(".")[0] + "\n")
        (job / "decode-events").touch()
    fleet = app = watcher = None
    try:
        (job / "fleet/api-key").write_text(secrets.token_hex(32) + "\n")
        with (job / "fleet.log").open("w") as log:
            fleet = subprocess.Popen(fleet_cmd, env=dict(os.environ, FUSION_NODE_TMP=scratch),
                                     stdout=log, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + args.ready_timeout
        while not inventory(job, hosts, args.gpus):
            if stopped.wait(1) or (job / "stop-fleet").exists():
                return 143
            if fleet.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError(f"fleet failed to start, see {job}/fleet.log and node logs")
        if args.decode_events:
            watcher = subprocess.Popen([sys.executable, str(HERE / "decode/clockprobe.py"), "--watch", str(job), *hosts])
        snapshot(job, phase, "start")
        if fleet.poll() is not None or stopped.is_set() or (job / "stop-fleet").exists():
            raise RuntimeError("fleet stopped before launch")
        started = time.time()
        app = subprocess.Popen(app_cmd, env=dict(os.environ, PYTHONPATH=str(HERE.parents[1] / "src")))
        aborted = False
        while app.poll() is None:
            if stopped.wait(1) or (job / "stop-fleet").exists() or fleet.poll() is not None:
                aborted = True
                app.terminate()
                wait_or_stop(app, 120)
                break
        ended = time.time()
        code = app.returncode
        if aborted or fleet.poll() is not None:
            code = code or 1
        out.mkdir(exist_ok=True)
        # Preserve narrower application windows recorded by the shard and per-node drivers.
        for name, value in (("started_at", started), ("ended_at", ended), ("launcher_exit_code", code)):
            if not (out / name).exists():
                (out / name).write_text(f"{value}\n")
        if args.decode_events:
            (decode / "plan.json").write_text(json.dumps(dict(hosts=hosts, gpus_per_node=args.gpus,
                start_epoch_s=float((out / "started_at").read_text()),
                end_epoch_s=float((out / "ended_at").read_text())), indent=2) + "\n")
        if fleet.poll() is None and not stopped.is_set():
            snapshot(job, phase, "end")
    finally:
        if app and app.poll() is None:
            app.terminate()
            wait_or_stop(app, 120)
        (job / "stop-fleet").touch()
        if watcher:
            wait_or_stop(watcher, 5)
        fleet_rc = wait_or_stop(fleet, 75) if fleet else 1
        (job / "fleet/api-key").unlink(missing_ok=True)
    if stopped.is_set():
        return 143
    return code or fleet_rc


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--job", required=True, type=Path, help="new directory on shared storage")
    p.add_argument("--gpus", type=int, default=8, help="GPUs per allocated host")
    p.add_argument("--cpus", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 96)))
    p.add_argument("--ready-timeout", type=int, default=1200, help="seconds for all servers to become ready")
    p.add_argument("--decode-events", action="store_true", help="instrument vLLM forwards with CUDA events")
    p.add_argument("--dry-run", action="store_true", help="print the commands for a hypothetical allocation")
    p.add_argument("--nodes", type=int, default=1, help="host count for --dry-run only")
    p.add_argument("layout", choices=("shards", "pernode", "global", "refill"))
    p.add_argument("options", nargs=argparse.REMAINDER, help="arguments for the selected launcher")
    args = p.parse_args()
    args.job = args.job.resolve()
    if args.ready_timeout < 1:
        p.error("--ready-timeout must be positive")
    if args.layout == "global" and not any(x.split("=")[0] == "--profile" for x in args.options):
        p.error("global needs --profile, for example global --profile c4-main8")
    if args.layout == "refill" and not any(x.split("=")[0] == "--budget-s" for x in args.options):
        p.error("refill needs --budget-s, for example refill --budget-s 600 --levels 1,4")
    if args.dry_run:
        hosts = [f"node-{n}" for n in range(args.nodes)]
    else:
        for name in ("SLURM_JOB_ID", "SLURM_JOB_NODELIST", "FUSION_SCRATCH"):
            if not os.environ.get(name):
                p.error(f"missing {name}, run in an allocation or use --dry-run")
        hosts = subprocess.check_output(["scontrol", "show", "hostnames", os.environ["SLURM_JOB_NODELIST"]],
                                        text=True).split()
    fleet, app = commands(args.job, args.layout, args.options, hosts, args.gpus, args.cpus)
    if args.dry_run:
        print(json.dumps({"hosts": hosts, "fleet": fleet, "application": app}, indent=2))
        return 0
    os.umask(0o077)
    stopped = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, lambda *_: stopped.set())
    return run(args, hosts, fleet, app, stopped)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        sys.exit(f"StellarAI: {error}")
