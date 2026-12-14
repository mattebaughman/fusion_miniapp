"""Launch one local AUTONMI application per prepared model endpoint under Slurm or Dragon."""

import argparse
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import time

from collect import collect, load
from inputs import assignments, inventory
from node import app_command, write_json

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
from fusion_miniapp import knobs


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--job", type=Path, required=True, help="shared model fleet directory")
    p.add_argument("--out", type=Path, required=True, help="new shared attempt directory")
    p.add_argument("--node-tmp", type=Path, help="absolute local MPS root, defaults to JOB/node-tmp.txt")
    p.add_argument("--hosts", help="ordered subset of short hostnames, comma-separated")
    p.add_argument("--launcher", choices=("slurm", "dragon"), default="slurm")
    p.add_argument("--venv", type=Path, default=Path(sys.prefix), help="application environment")
    p.add_argument("--dragon-venv", type=Path, help="Dragon environment, defaults to --venv")
    p.add_argument("--network-prefix", help="Dragon interface regex")
    p.add_argument("--campaigns", type=int, default=64, help="campaigns per GPU")
    p.add_argument("--populations", type=int, default=1, help="populations per GPU")
    p.add_argument("--workers", type=int, default=8, help="workers per population")
    p.add_argument("--first", type=int, help="first campaign ID, otherwise use agents.first")
    p.add_argument("--knobs", action="append", default=[], type=Path, help="extra YAML overlay, repeatable")
    p.add_argument("--stagger-batch", type=int)
    p.add_argument("--stagger-interval", type=float)
    p.add_argument("--max-num-seqs", type=int, default=4096, help="must agree with the running servers")
    p.add_argument("--short-context", action="store_true", help="permit pins above full-context KV capacity")
    p.add_argument("--seconds", type=int, help="stop after this many seconds including supervisor startup")
    p.add_argument("--grace", type=int, default=45, help="seconds given to each application to finish its record")
    p.add_argument("--min-mem-gib", type=float, default=75, help="stop below this much available memory per host")
    p.add_argument("--dry-run", action="store_true", help="print plan and commands without contacting the fleet")
    a = p.parse_args(argv)
    if min(a.campaigns, a.populations, a.workers, a.max_num_seqs, a.grace) < 1 or a.campaigns % a.populations:
        p.error("counts must be positive and populations must divide campaigns per GPU")
    if (a.first is not None and a.first < 0 or a.seconds is not None and a.seconds < 1 or
            a.stagger_batch is not None and a.stagger_batch < 1 or
            any(x < 0 or not math.isfinite(x) for x in (a.min_mem_gib, a.stagger_interval or 0))):
        p.error("invalid first campaign, duration, staggering or memory limit")
    a.job, a.out = a.job.resolve(), a.out.resolve()
    a.venv = a.venv.resolve()
    a.dragon_venv = (a.dragon_venv or a.venv).resolve()
    return a


def plan_run(a):
    nodes = inventory(a.job, a.hosts.split(",") if a.hosts else None)
    if a.node_tmp is None:
        a.node_tmp = Path((a.job / "node-tmp.txt").read_text().strip())
    if not a.node_tmp.is_absolute():
        raise ValueError("node-tmp must be absolute")
    machines = ROOT / "knobs/machines"
    files = [machines / "stellar_ai.yaml", machines / "stellar_ai_nemotron.yaml", *a.knobs]
    config = knobs.load(preset="hundredk", paths=files)
    first = config["agents"]["first"] if a.first is None else a.first
    roles = ["coordinator", "generator", "evaluator", *(f"monitor{i}" for i in range(config["campaign"]["slots"]))]
    items = list(assignments(nodes, a.campaigns, first))
    per_gpu = a.campaigns * len(roles)
    if per_gpu > a.max_num_seqs:
        raise ValueError(f"{per_gpu} agents pinned per server exceeds --max-num-seqs={a.max_num_seqs}")
    commit = None
    if shutil.which("git"):
        revision = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True)
        if revision.returncode == 0:
            commit = revision.stdout.strip()
    plan = dict(job=str(a.job), launcher=a.launcher, venv=str(a.venv), node_tmp=str(a.node_tmp),
                commit=commit, sim="real", llm="openai", preset="hundredk",
                runtime_topology=f"{a.launcher} supervisors with one local miniapp per GPU",
                hosts=list(nodes), nodes=nodes, assignments=items, shards=len(items),
                campaigns_per_shard=a.campaigns, campaigns=len(items) * a.campaigns,
                hosted_agents=len(items) * per_gpu, populations_per_shard=a.populations,
                workers_per_population=a.workers, stagger_batch=a.stagger_batch, stagger_interval=a.stagger_interval,
                knobs=[str(path.resolve()) for path in files], min_mem_gib=a.min_mem_gib, grace=a.grace,
                seconds=a.seconds, short_context=a.short_context)
    pins = dict(roles=roles, first_campaign=first, campaigns=plan["campaigns"], hosted_agents=plan["hosted_agents"],
                servers=len(items), max_num_seqs=a.max_num_seqs, streams=a.max_num_seqs * len(items),
                pinned_per_server={item["endpoint"]: per_gpu for item in items})
    return plan, pins


def preflight(a, plan, pins):
    selected = a.out / "selected-fleet"
    (selected / "fleet").mkdir(parents=True)
    (selected / "nodes").mkdir()
    (selected / "fleet/endpoints").write_text("\n".join(pins["pinned_per_server"]) + "\n")
    write_json(selected / "pinned.json", pins)
    # Keep the key in the fleet directory. The capacity checker reads it through a temporary link.
    with ExitStack() as links:
        for path in ["fleet/api-key", *(f"nodes/{host}" for host in plan["hosts"])]:
            link = selected / path
            link.symlink_to(a.job / path)
            links.callback(link.unlink)
        cmd = [sys.executable, str(HERE.parent / "check_kv_capacity.py"), str(selected)]
        if a.short_context:
            cmd.append("--short-context")
        subprocess.run(cmd, check=True)


def command(a, plan, deadline):
    hosts = ",".join(plan["hosts"])
    worker = [sys.executable, str(HERE / "node.py"), "--run", str(a.out), "--deadline", str(deadline)]
    count = str(len(plan["hosts"]))
    if a.launcher == "slurm":
        cpus = min(len(node["cpus"]) for node in plan["nodes"].values())
        gpus = plan["shards"] // len(plan["hosts"])
        return ["srun", "--overlap", f"--cpus-per-task={cpus}", f"--gres=gpu:{gpus}",
                "-N", count, "-n", count, "--ntasks-per-node=1", "--cpu-bind=none",
                "--kill-on-bad-exit=0", "-w", hosts, *worker]
    network = ["--network-prefix", a.network_prefix] if a.network_prefix else []
    return [str(a.dragon_venv / "bin/python"), "-m", "dragon", "-w", "slurm", "-N", count,
            "--hostlist", hosts, "-t", "tcp", "-o", "tcp", *network, "-l", "dragon_file=INFO",
            "-l", "actor_file=INFO", str(HERE / "coordinator.py"), str(a.out), hosts, *worker]


def execute(a, plan):
    deadline = time.time() + a.seconds if a.seconds else 0
    cmd = command(a, plan, deadline)
    (a.out / "command.txt").write_text(shlex.join(cmd) + "\n")
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    srun = shutil.which("srun")
    if not srun:
        raise RuntimeError("srun is unavailable")
    if a.launcher == "dragon":
        env.update(VIRTUAL_ENV=str(a.dragon_venv), PATH=f"{a.dragon_venv}/bin:{env['PATH']}")
        env.setdefault("DRAGON_DEFAULT_SEG_SZ", str(64 * 1024 ** 3))
        env.pop("DRAGON_PATCH_TORCH", None)
        # Dragon invokes srun internally. Share the reservation's GPUs and CPUs with the model servers.
        wrapper = a.out / "bin/srun"
        wrapper.parent.mkdir()
        wrapper.write_text('#!/bin/sh\nexec "$SHARDS_SRUN" --overlap --cpus-per-task="$SHARDS_CPUS" '
                           '--gres="gpu:$SHARDS_GPUS" "$@"\n')
        wrapper.chmod(0o700)
        env.update(PATH=f"{wrapper.parent}:{env['PATH']}", SHARDS_SRUN=srun,
                   SHARDS_CPUS=str(min(len(node["cpus"]) for node in plan["nodes"].values())),
                   SHARDS_GPUS=str(plan["shards"] // len(plan["hosts"])))
    watch = [sys.executable, str(HERE / "progress.py"), "--run", str(a.out), "--shards", str(plan["shards"]),
             "--pid", str(os.getpid()), "--deadline", str(deadline), "--endpoints",
             str(a.out / "selected-fleet/fleet/endpoints"), "--api-key-file", str(a.job / "fleet/api-key")]
    with (a.out / "progress.log").open("w") as log, (a.out / "launcher.log").open("w") as console:
        monitor = subprocess.Popen(watch, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            proc = subprocess.Popen(cmd, cwd=a.out, env=env, stdout=console, stderr=subprocess.STDOUT,
                                    start_new_session=True)
            # A blocked step may never start the node helpers that normally enforce the deadline.
            stop_by = None
            while proc.poll() is None:
                if stop_by is None and ((deadline and time.time() >= deadline) or (a.out / "stop-shards").exists()):
                    (a.out / "stop-shards").touch()
                    stop_by = time.monotonic() + a.grace + 60
                if stop_by is not None and time.monotonic() > stop_by:
                    proc.terminate()
                    try:
                        proc.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                    break
                time.sleep(0.5)
            rc = proc.returncode
        finally:
            (a.out / "progress-stop").touch()
            try:
                monitor.wait(timeout=60)
            except subprocess.TimeoutExpired:
                monitor.kill()
                monitor.wait()
    return rc, monitor.returncode


def main(argv=None):
    a = arguments(argv)
    plan, pins = plan_run(a)
    if a.dry_run:
        print(json.dumps(plan, indent=2))
        print(shlex.join(command(a, plan, 0)))
        for item in plan["assignments"]:
            directory = a.out / "out" / item["host"] / f"shard-{item['index']}"
            print(shlex.join(app_command(plan, item, directory)))
        return 0
    if not os.access(a.venv / "bin/python", os.X_OK):
        raise RuntimeError("--venv must name a Python environment with bin/python")
    if a.launcher == "dragon" and not os.access(a.dragon_venv / "bin/python", os.X_OK):
        raise RuntimeError("--dragon-venv must name a Python environment with bin/python")
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("execute inside the model fleet allocation or use --dry-run")
    a.out.mkdir(parents=True, mode=0o700)
    write_json(a.out / "dev-plan.json", plan)
    preflight(a, plan, pins)
    for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        signal.signal(sig, lambda *_: (a.out / "stop-shards").touch())
    (a.out / "started_at").write_text(f"{time.time()}\n")
    try:
        rc, monitor_rc = execute(a, plan)
    finally:
        (a.out / "ended_at").write_text(f"{time.time()}\n")
    (a.out / "launcher_exit_code").write_text(f"{rc}\n")
    return finish(a, rc, monitor_rc)


def finish(a, rc, monitor_rc):
    report = collect(a.out)
    # Preserve the shard results if the native merge fails or is interrupted.
    ready = not rc and report["complete"]
    report.update(launcher_exit=rc, monitor_exit=monitor_rc, complete=False)
    write_json(a.out / "dev_summary.json", report)
    if not ready:
        print(f"Partial or failed attempt. See {a.out / 'dev_summary.json'}", file=sys.stderr)
        return 1
    records = [str(a.out / row["dir"] / "run") for row in report["shards"]]
    subprocess.run([str(a.venv / "bin/python"), "-m", "fusion_miniapp.merge_records", *records,
                    "--out", str(a.out / "out")], env=dict(os.environ, PYTHONPATH=str(ROOT / "src")), check=True)
    # The merger permits archived records without agents.jsonl. Fresh runs need verified rows.
    merged = load(a.out / "out/run_record.json")
    report.update(merge=merged.get("status"), verified_rows=bool(merged.get("results_sha256")))
    report["complete"] = report["merge"] == "pass" and report["verified_rows"]
    write_json(a.out / "dev_summary.json", report)
    if not report["complete"]:
        print(f"Missing passing merge or campaign digest. See {a.out / 'dev_summary.json'}", file=sys.stderr)
        return 1
    if monitor_rc:
        print(f"Progress monitor exited {monitor_rc}, check progress.log", file=sys.stderr)
    print(f"Merged {len(records)} shards in {a.out / 'out/run_record.json'}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, KeyError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"shards: {error}")
