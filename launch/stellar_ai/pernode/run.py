"""Launch one single-node Dragon runtime per selected model host in a Slurm allocation."""

import argparse
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time
import zlib

from pernode_node import build_command, write_json
from pernode_records import merge_inputs, summarize

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / "shards"))
sys.path.insert(0, str(ROOT / "src"))
from inputs import inventory
from fusion_miniapp import knobs


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--job", type=Path, required=True, help="prepared fleet directory")
    p.add_argument("--out", type=Path, required=True, help="new shared attempt directory")
    p.add_argument("--hosts", help="ordered list of selected short hostnames, comma separated")
    p.add_argument("--node-tmp", type=Path, help="absolute local scratch root, default from JOB/node-tmp.txt")
    p.add_argument("--venv", type=Path, default=Path(sys.prefix), help="environment containing Dragon and AUTONMI")
    p.add_argument("--campaigns", type=int, help="total campaigns across hosts (default 64 per host)")
    p.add_argument("--populations", type=int, default=8, help="populations per host")
    p.add_argument("--workers", type=int, default=2, help="simulation workers per population")
    p.add_argument("--knobs", action="append", default=[], type=Path, help="additional YAML overlay, repeatable")
    p.add_argument("--stagger-batch", type=int)
    p.add_argument("--stagger-interval", type=float)
    p.add_argument("--max-num-seqs", type=int, default=4096)
    p.add_argument("--short-context", action="store_true", help="allow counts above full-length KV capacity")
    p.add_argument("--seconds", type=int, help="stop after this many seconds including step startup")
    p.add_argument("--grace", type=int, default=90, help="seconds for interrupted records before group shutdown")
    p.add_argument("--min-mem-gib", type=float, default=75)
    p.add_argument("--dry-run", action="store_true", help="print the plan and commands without starting a step")
    a = p.parse_args(argv)
    if any(n is not None and n < 1 for n in (a.campaigns, a.populations, a.workers, a.stagger_batch,
                                             a.max_num_seqs, a.seconds, a.grace)):
        p.error("counts and time limits must be positive")
    if any(val < 0 or not math.isfinite(val) for val in (a.min_mem_gib, a.stagger_interval or 0)):
        p.error("invalid minimum memory or stagger interval")
    a.job, a.out, a.venv = a.job.resolve(), a.out.resolve(), a.venv.resolve()
    return a


def plan_run(a):
    nodes = inventory(a.job, a.hosts.split(",") if a.hosts else None)
    tmp = a.node_tmp or Path((a.job / "node-tmp.txt").read_text().strip())
    if not tmp.is_absolute():
        raise ValueError("node-tmp must be absolute")
    total = a.campaigns or 64 * len(nodes)
    if total % (len(nodes) * a.populations):
        raise ValueError("campaigns must divide evenly across hosts and populations")
    count = total // len(nodes)
    machines = ROOT / "knobs/machines"
    files = [machines / "stellar_ai.yaml", machines / "stellar_ai_nemotron.yaml", *a.knobs]
    config = knobs.load(preset="hundredk", paths=files)
    config["agents"]["count"] = total
    config["llm"]["mode"] = "openai"
    config = knobs.validate(config, modes=("async", "generations"))
    first = config["agents"]["first"]
    roles = ["coordinator", "generator", "evaluator", *(f"monitor{i}" for i in range(config["campaign"]["slots"]))]
    per, pinned = {}, {}
    for index, (host, info) in enumerate(nodes.items()):
        offset = first + index * count
        per[host] = dict(info, first=offset, count=count, slice=f"{index}/{len(nodes)}")
        urls = info["endpoints"]
        pinned.update(dict.fromkeys(urls, 0))
        # Flowgentic AgentAffinity for equal-weight replicas on this host only.
        for i in range(offset, offset + count):
            for role in roles:
                pinned[urls[zlib.crc32(f"a{i}/{role}".encode()) % len(urls)]] += 1
    if max(pinned.values()) > a.max_num_seqs:
        raise ValueError("agent pins exceed --max-num-seqs on at least one endpoint")
    pins = dict(roles=roles, first_campaign=first, campaigns=total, hosted_agents=sum(pinned.values()),
                servers=len(pinned), max_num_seqs=a.max_num_seqs, streams=len(pinned) * a.max_num_seqs,
                pinned_per_server=pinned, layout="pernode")
    rev = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True)
    plan = dict(layout="pernode", dmode="single", nodes=len(nodes), hosts=list(nodes), per_node=per,
                job=str(a.job), venv=str(a.venv), node_tmp=str(tmp), campaigns=total, campaigns_per_node=count,
                hosted_agents=pins["hosted_agents"], populations_per_node=a.populations,
                workers_per_population=a.workers, sim="real", llm="openai", preset="hundredk",
                knobs=[str(path.resolve()) for path in files], commit=rev.stdout.strip() or None,
                short_context=a.short_context, stagger_batch=a.stagger_batch, stagger_interval=a.stagger_interval,
                seconds=a.seconds, grace=a.grace, min_mem_gib=a.min_mem_gib)
    return plan, pins


def preflight(a, plan, pins):
    (a.out / "fleet").mkdir()
    (a.out / "nodes").mkdir()
    write_json(a.out / "pinned.json", pins)
    (a.out / "fleet/endpoints").write_text("\n".join(pins["pinned_per_server"]) + "\n")
    with ExitStack() as links:
        for name in ["fleet/api-key", *(f"nodes/{h}" for h in plan["hosts"])]:
            link = a.out / name
            link.symlink_to(a.job / name)
            links.callback(link.unlink)
        cmd = [sys.executable, str(HERE.parent / "check_kv_capacity.py"), str(a.out)]
        if a.short_context:
            cmd.append("--short-context")
        subprocess.run(cmd, check=True)


def command(a, plan):
    count = str(plan["nodes"])
    cpus = min(len(row["cpus"]) for row in plan["per_node"].values())
    gpus = len(plan["per_node"][plan["hosts"][0]]["visible_devices"])
    return ["srun", "--overlap", "-N", count, "-n", count, "--ntasks-per-node=1",
            "--cpu-bind=none", f"--cpus-per-task={cpus}", f"--gres=gpu:{gpus}", "--kill-on-bad-exit=0",
            "-w", ",".join(plan["hosts"]), sys.executable, str(HERE / "pernode_node.py"), "--run", str(a.out)]


def collect(a, plan, rc):
    report = summarize(a.out, plan["hosts"])
    report.update(launcher_exit=rc, merge="skipped")
    try:
        folders = merge_inputs(a.out, plan)
        with (a.out / "merge.log").open("w") as log:
            subprocess.run([str(a.venv / "bin/python"), "-m", "fusion_miniapp.merge_records",
                            *map(str, folders), "--out", str(a.out / "out")],
                           env=dict(os.environ, PYTHONPATH=str(ROOT / "src")), check=True,
                           stdout=log, stderr=subprocess.STDOUT)
        combined = json.loads((a.out / "out/run_record.json").read_text())
        report["merge"] = combined["status"]
        report["verified_rows"] = bool(combined.get("results_sha256"))
    except (OSError, KeyError, TypeError, ValueError, AttributeError, subprocess.CalledProcessError) as exc:
        report["merge_error"] = str(exc)
    report["complete"] = (rc == 0 and report["all_passed"] and report["merge"] == "pass"
                          and report.get("verified_rows", False))
    write_json(a.out / "pernode_summary.json", report)
    print(f"{report['records_complete']} complete records, {report['records_partial']} partial, "
          f"{len(report['hosts_without_record'])} missing. See {a.out / 'pernode_summary.json'}")
    return 0 if report["complete"] else 1


def main(argv=None):
    a = arguments(argv)
    plan, pins = plan_run(a)
    cmd = command(a, plan)
    if a.dry_run:
        print(json.dumps({"plan": plan, "pins": pins}, indent=2))
        print(shlex.join(cmd))
        for host in plan["hosts"]:
            print(shlex.join(build_command(plan, host, a.out / "out" / host)))
        return 0
    if not os.environ.get("SLURM_JOB_ID") or not os.access(a.venv / "bin/python", os.X_OK):
        raise RuntimeError("use a Python environment inside the fleet allocation or pass --dry-run")
    a.out.mkdir(parents=True, mode=0o700)
    preflight(a, plan, pins)
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda *_: (a.out / "stop-pernode").touch())
    start = time.time()
    plan["deadline"] = start + a.seconds if a.seconds else 0
    write_json(a.out / "pernode-plan.json", plan)
    (a.out / "command.txt").write_text(shlex.join(cmd) + "\n")
    (a.out / "started_at").write_text(f"{start}\n")
    try:
        with (a.out / "launcher.log").open("w") as log:
            rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True).returncode
    finally:
        (a.out / "ended_at").write_text(f"{time.time()}\n")
    (a.out / "launcher_exit_code").write_text(f"{rc}\n")
    return collect(a, plan, rc)


if __name__ == "__main__":
    os.umask(0o077)
    try:
        sys.exit(main())
    except (OSError, RuntimeError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        sys.exit(f"pernode: {exc}")
