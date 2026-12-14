"""Run or replay a single Dragon runtime across a prepared StellarAI fleet."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import resource
import runpy
import secrets
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from urllib.parse import urlsplit
import zlib

if __package__:
    from . import routes
else:
    import routes

HERE = Path(__file__).resolve()
ROOT = HERE.parents[3]
APP = ROOT / "src/fusion_miniapp/layer_autonmi.py"
KNOBS = [str(ROOT / "knobs/machines" / name) for name in ("stellar_ai.yaml", "stellar_ai_nemotron.yaml")]
# (campaigns per GPU, routing). Environment selection belongs to the caller.
PROFILES = {"c1-global8": (8, "global"), "c2-global64": (64, "global"), "c3-global780": (780, "global"),
            "c4-main8": (8, "global"), "c5-global180": (180, "global"), "c6-local180": (180, "local")}
GPUS = WORKERS = 8
ROLES = ["coordinator", "generator", "evaluator", "monitor0", "monitor1"]
MODEL = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4"
COUNTER_NAME = "inner_loop_gpus.count"
ERRORS = (OSError, ValueError, KeyError, TypeError, AttributeError, subprocess.SubprocessError)


def require(test, explanation):
    if not test:
        raise ValueError(explanation)


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")
    tmp.replace(path)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def endpoints(hosts):
    return [f"http://{host}:{port}" for host in hosts for port in range(8100, 8100 + GPUS)]


def plan(job, profile):
    """Validate the layout and estimate AgentAffinity pins without contacting servers."""
    urls = (job / "fleet/endpoints").read_text().splitlines()
    hosts = list(dict.fromkeys(urlsplit(u).hostname for u in urls))
    require(hosts and all(h and re.fullmatch("[a-z0-9][a-z0-9-]*", h) for h in hosts)
            and urls == endpoints(hosts), "need contiguous eight-server blocks in the physical fleet")
    for host in hosts:
        node = job / "nodes" / host
        hw = read(node / "hardware.json")
        require(hw["host"] == host and (node / "fleet/endpoints").read_text().splitlines() == endpoints([host]),
                f"hardware or endpoint manifest differs for {host}")
        require(list(map(str, hw["visible_devices"])) == list(map(str, range(GPUS))) and len(hw["cpus"]) >= 2 * GPUS,
                f"{host} needs eight visible GPU ordinals (0 through 7) and at least 16 CPUs")
    density, mode = PROFILES[profile]
    local = mode == "local"
    clients = endpoints(["127.0.0.1"]) if local else urls
    n = len(urls) * density
    # Each host gets eight contiguous populations. For local routing, bound each
    # port over all host blocks because Dragon chooses their physical order.
    blocks = [[0] * len(clients) for _ in range(len(hosts) if local else 1)]
    for i in range(n):
        block = blocks[i // (GPUS * density) if local else 0]
        for role in ROLES:
            block[zlib.crc32(f"a{i}/{role}".encode()) % len(block)] += 1
    per = [max(column) for column in zip(*blocks)] * (len(hosts) if local else 1)
    flags = (ROOT / "launch/stellar_ai_model.env").read_text()
    limits = set(re.findall(r"--max-num-seqs\s+(\d+)", flags))
    require(len(limits) == 1, "cannot identify the model sequence limit")
    cap = int(limits.pop())
    require(max(per) <= cap, "pinned workload exceeds the server sequence limit")
    return {"profile": profile, "hosts": hosts, "populations": len(urls), "workers_per_population": WORKERS,
            "campaigns": n, "cuda_evaluations": n * 32, "client_endpoints": clients,
            "pinned": {"campaigns": n, "hosted_agents": n * len(ROLES), "roles": ROLES, "first_campaign": 0,
                       "servers": len(urls), "max_num_seqs": cap, "pinned_per_server": dict(zip(urls, per)),
                       "min": min(per), "max": max(per), "endpoints_mode": mode}}


def native(out, app_options):
    """Executed by Dragon on the head. Run the unmodified application entry point."""
    from dragon.native.machine import Node, System

    request = read(out / "request.json")
    nodes = [{"huid": str(huid), "host": Node(huid).hostname.split(".", 1)[0].lower()} for huid in System().nodes]
    job = os.environ["SLURM_JOB_ID"]
    require(job == request["job"] and sorted(n["host"] for n in nodes) == sorted(request["hosts"]),
            "Dragon membership differs from the fleet")
    try:
        with (out / "runtime-membership.json").open("x") as stream:
            json.dump({"job": job, "runtime_slurm_job_id": job, "nodes": nodes, "head_pid": os.getpid(),
                       "nonce": request["nonce"]}, stream)
    except FileExistsError:
        (out / "duplicate-runtime-head").touch()
        raise
    sys.argv = [str(APP), *app_options]
    sys.path.insert(0, str(APP.parent))
    try:
        runpy.run_path(str(APP), run_name="__main__")
        code = 0
    except SystemExit as exc:
        code = exc.code if type(exc.code) is int else int(exc.code is not None)
    save(out / "native-exit.json", {"nonce": request["nonce"], "exit_code": code})
    return code


def launch_env(tmp, out, hosts):
    env = os.environ.copy()
    for key in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY",
                "PYTHONHOME", "DRAGON_PATCH_TORCH"):
        env.pop(key, None)
    cpus = int(env.get("SLURM_CPUS_PER_TASK", 96))
    require(cpus >= 16, "invalid Slurm CPU count")
    # Dragon's own srun needs to overlap the step that serves the fleet.
    srun = shutil.which("srun")
    require(srun, "srun required")
    tools = out / "bin"
    tools.mkdir()
    wrapper = tools / "srun"
    wrapper.write_text(f'#!/bin/sh\nexec {shlex.quote(srun)} --overlap --cpus-per-task={cpus} --gres=gpu:{GPUS} "$@"\n')
    wrapper.chmod(0o700)
    no_proxy = ",".join(["localhost", "127.0.0.1", *hosts])
    env.update(PATH=f"{tools}:{Path(sys.executable).parent}:{env['PATH']}", PYTHONPATH=str(ROOT / "src"),
               PYTHONUNBUFFERED="1", PYTHONNOUSERSITE="1", GIT_OPTIONAL_LOCKS="0",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TMPDIR=str(tmp),
               CUDA_MPS_PIPE_DIRECTORY=str(tmp / "mps/pipe"), CUDA_MPS_LOG_DIRECTORY=str(tmp / "mps/log"),
               CUDA_VISIBLE_DEVICES=",".join(map(str, range(GPUS))), NO_PROXY=no_proxy, no_proxy=no_proxy)
    env.setdefault("DRAGON_DEFAULT_SEG_SZ", "68719476736")
    _, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (hard, hard))
    return env


def placement_receipts(out, hosts, node_counter):
    """Read the node-local counters in one bounded overlapping step after Dragon exits."""
    script = 'printf "%s %s\\n" "$(hostname -s)" "$(cat "$1")"'
    result = subprocess.run([str(out / "bin/srun"), f"--nodes={len(hosts)}", f"--ntasks={len(hosts)}",
                             "--ntasks-per-node=1", "-w", ",".join(hosts), "--job-name=gpu-placement",
                             "--kill-on-bad-exit=0", "/bin/sh", "-c", script, "placement", str(node_counter)],
                            capture_output=True, text=True, timeout=40, check=True)
    counts = {}
    for line in result.stdout.splitlines():
        host, count = line.split()
        require(host not in counts, f"duplicate receipt for {host}")
        counts[host] = int(count)
    save(out / "gpu-placement.json", {"read": True, "srun_exit_code": result.returncode, "per_host": counts,
                                     "expected_per_host": GPUS * WORKERS, "total": sum(counts.values())})


def verify_native(out, request):
    post = read(out / "postflight.json")
    proof = read(out / "runtime-membership.json")
    finished = read(out / "native-exit.json")
    hosts, job = request["hosts"], request["job"]
    density, mode = PROFILES[request["profile"]]
    populations = GPUS * len(hosts)
    n = density * populations
    require(hosts and len(set(hosts)) == len(hosts) and request["campaigns"] == n
            and request["cuda_evaluations"] == n * 32 and request["client_endpoints"] ==
            endpoints(["127.0.0.1"] if mode == "local" else hosts), "inconsistent workload shape")
    require(not (out / "duplicate-runtime-head").exists() and proof["job"] == post["job"] == job
            and proof["runtime_slurm_job_id"] == job and request["profile"] == post["profile"]
            and proof["nonce"] == request["nonce"] == finished["nonce"] == post["nonce"]
            and sorted(node["host"] for node in proof["nodes"]) == sorted(hosts)
            and len({node["huid"] for node in proof["nodes"]}) == len(hosts), "runtime identity differs")
    require(post["stopped"] is False and post["abort_reason"] is None and finished["exit_code"] == 0
            and (post["launcher_exit_code"] == 0 or post["post_record_teardown"] is True),
            post.get("abort_reason") or "stopped or unsuccessful native launch")
    placement = read(out / "gpu-placement.json")
    require(placement["read"] is True and placement["srun_exit_code"] == 0
            and placement["per_host"] == dict.fromkeys(hosts, GPUS * WORKERS)
            and placement["total"] == populations * WORKERS, "missing worker registrations")
    path = out / "out/run_record.json"
    record = read(path)
    cfg, counts, llm = record["autonmi"], record["counts"], record["llm_service"]
    require(record["run"]["slurm_job_id"] == job and cfg["runtime"] == "dragon" and cfg["ok"] is True
            and not cfg["failed_checks"] and cfg["populations"] == populations and cfg["workers_per_population"] == WORKERS
            and counts["expected_per_agent"]["sims"] == 32 and record["agent_layer"] == "autonmi"
            and record["knobs"]["llm"]["model"] == MODEL and record["campaign_mode"] == "async"
            and record["knobs"]["workers"]["gpu_per_worker"], "native configuration differs")
    totals = [counts[k] for k in ("agents_requested", "agents", "agents_failed", "sims")]
    totals.extend([llm["calls"], llm["errors"], record["devices"]["cuda"]])
    require(all(type(v) is int and v >= 0 for v in totals), "invalid native campaign, model or CUDA counters")
    require(record["status"] == "pass" and record["sim"] == "real" and record["llm"] == "openai"
            and counts["agents_requested"] == counts["agents"] == n and counts["agents_failed"] == 0
            and not counts["failed_agent_processes"] and llm["calls"] >= n and llm["errors"] == 0
            and counts["sims"] == record["devices"]["cuda"] == n * 32, "native scientific acceptance failed")
    return {"campaigns_completed": n, "model_calls": llm["calls"], "cuda_evaluations_observed": n * 32,
            "native_record_sha256": sha(path), "post_record_teardown": post["post_record_teardown"],
            "autonmi_versions": cfg["versions"], "flowgentic": record["versions"]["flowgentic"],
            "dragon": record["versions"]["dragonhpc"], "miniapp": record["run"]["miniapp_git"]}


def verify_campaigns(out, request):
    app_out = out / "out"
    first, roles = 0, ROLES
    campaigns_count = request["campaigns"]
    num_populations = len(request["hosts"]) * GPUS
    ids = {f"a{i}" for i in range(first, first+campaigns_count)}
    seen = set()
    campaigns = app_out / "agents.jsonl"
    with campaigns.open() as stream:
        for line in stream:
            campaign = json.loads(line)
            cid = campaign["agent_id"]
            require(cid in ids and cid not in seen and not campaign.get("error") and
                    campaign.get("fixture") == 0 and campaign["n_sims"] == 32 and
                    campaign["devices"] == {"cuda": 32} and campaign["touch_checks"] == {"pass": 32},
                    "missing, duplicate, unsuccessful, or non-CUDA campaign")
            seen.add(cid)
    require(seen == ids, "incomplete campaign rows")
    role_ids = set()
    populations = {h: 0 for h in request["hosts"]}
    for i in range(num_populations):
        part = f"p{i:03d}"
        metadata = read(app_out / "populations" / part / "population.json")
        host = metadata["node"].split(".", 1)[0].lower()
        expected_roles = campaigns_count // num_populations * 5
        require(metadata["index"] == i and host in populations and metadata["backend_nodes"] == [metadata["node"]] and
                metadata["agents"] == expected_roles and metadata["outcomes"] == {"done": expected_roles} and not metadata["errors"],
                "population backend did not stay on its declared host")
        populations[host] += 1
        with (app_out / "app" / f"agents-{part}.jsonl").open() as stream:
            for line in stream:
                item = json.loads(line)
                owner, separator, role = item["agent_id"].partition("/")
                token = (owner, role)
                require(separator and owner == item["campaign"] and owner in ids and role in roles and
                        (int(owner[1:])-first) // (campaigns_count//num_populations) == i and
                        item["role"] == ("monitor" if role.startswith("monitor") else role) and token not in role_ids and
                        item["population"] == i and item["finished"] is True and
                        item["status"] == "done" and not item.get("error"), "duplicate, incomplete or incorrect hosted role")
                role_ids.add(token)
    require(len(role_ids) == campaigns_count * 5 and set(populations.values()) == {GPUS}, "incomplete roles or unbalanced populations")
    return {"unique_successful_campaigns": len(seen), "unique_finished_roles": len(role_ids),
            "campaign_rows_sha256": sha(campaigns), "populations_by_host": populations}


def fleet_snapshot(job, hosts):
    """Read the most recent complete per-host collector frame; take no metrics from the client aliases."""
    snapshots, gpu_ids = {}, set()
    for host in hosts:
        path = job / "nodes" / host / "resources.jsonl"
        with path.open("rb") as stream:
            stream.seek(max(0, path.stat().st_size - 2097152))
            lines = stream.read().splitlines()
        sample = None
        expected = set(endpoints([host]))
        for line in reversed(lines):
            try:
                trial = json.loads(line)
            except ValueError:
                continue
            if trial.get("event") == "sample" and set(trial.get("endpoints", {})) == expected:
                if all("metrics" in e for e in trial["endpoints"].values()):
                    sample = trial
                    break
        require(sample and sample["host"].split(".")[0] == host and 0 <= time.time() - sample["t"] <= 35,
                f"missing fresh physical endpoint metrics for {host}")
        gpus = sample["gpus"]
        require(len(gpus) == 8 and {g["index"] for g in gpus} == set(range(8)) and
                all(re.fullmatch(r"NVIDIA B200(?: [0-9]+GB)?", g["name"]) and
                    re.fullmatch(r"GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", g["uuid"], re.I) for g in gpus),
                f"unexpected physical GPUs on {host}")
        host_gpu_uuids = sorted(g["uuid"].lower() for g in gpus)
        gpu_ids.update(host_gpu_uuids)
        for url, observed in sample["endpoints"].items():
            metrics = observed["metrics"]
            token = [v for k,v in metrics.items() if k.startswith("vllm:generation_tokens_total{") and f'model_name="{MODEL}"' in k]
            done = [v for k,v in metrics.items() if k.startswith("vllm:request_success_total{") and f'model_name="{MODEL}"' in k
                    and ('finished_reason="length"' in k or 'finished_reason="stop"' in k)]
            started = metrics["process_start_time_seconds"]
            require(len(token) == 1 and done and 0 <= time.time()-observed["t"] <= 35 and started > 0 and
                    all(type(v) in (float, int) and math.isfinite(v) and v >= 0 for v in [*token, *done, started]),
                    f"invalid physical model counters for {url}")
            snapshots[url] = {"time": observed["t"], "tokens": token[0], "requests": sum(done), "process_start": started,
                              "host_gpu_uuids": host_gpu_uuids}
    require(len(gpu_ids) == len(snapshots) == len(hosts) * GPUS, "physical GPUs or endpoint counters are missing or duplicated")
    return snapshots


def failed_role(app_out, offsets):
    """Read newly completed hosted-role JSON lines with a bounded amount of I/O per polling cycle."""
    for path in sorted((app_out/"app").glob("agents-p*.jsonl")):
        start = offsets.get(path, 0)
        with path.open("rb") as stream:
            stream.seek(start)
            block = stream.read(512 * 1024)
        stop = block.rfind(b"\n") + 1
        if not stop:
            continue
        offsets[path] = start + stop
        for line in block[:stop].splitlines():
            if b'"failed"' in line:
                record = json.loads(line)
                if record.get("status") == "failed" and record.get("error"):
                    return str(record.get("agent_id", "unknown"))
    return None


def physical_deltas(out, request):
    before = read(out / "physical-before.json")
    after = read(out / "physical-after.json")
    expected = endpoints(request["hosts"])
    require(len(set(expected)) == len(request["hosts"]) * GPUS and
            (out / "physical-endpoints").read_text().splitlines() == expected and
            set(expected) == set(before) == set(after), "incomplete physical snapshots or inconsistent physical endpoint order")
    deltas = {}
    for url, end in after.items():
        begin = before[url]
        counters = [frame[k] for frame in (begin, end) for k in ("time", "process_start", "tokens", "requests")]
        require(all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in counters) and
                end["time"] > begin["time"] and end["process_start"] == begin["process_start"] and
                len(set(end["host_gpu_uuids"])) == 8 and
                end["host_gpu_uuids"] == begin["host_gpu_uuids"] and
                end["tokens"] > begin["tokens"] and end["requests"] > begin["requests"], f"missing positive same-process deltas for {url}")
        deltas[url] = {"completed_requests": end["requests"]-begin["requests"], "generated_tokens": end["tokens"]-begin["tokens"]}
    groups = [set(after[f"http://{h}:8100"]["host_gpu_uuids"]) for h in request["hosts"]]
    require(len(set.union(*groups)) == len(request["hosts"]) * GPUS and all(set(after[f"http://{h}:{p}"]["host_gpu_uuids"]) == group
            for h, group in zip(request["hosts"], groups) for p in range(8100, 8108)), "physical GPU UUIDs changed by host or endpoint")
    return deltas


def verify_routes(out, request):
    physical = {(h, port) for h in request["hosts"] for port in range(8100, 8108)}
    result = routes.process(out / "out", physical)
    counts = result["sample_counts"]
    require(result["route_evidence"] == "consistent_sample" and not result["consistency_errors"]
            and result["populations_physically_attributed"] == len(physical)
            and result["model_endpoint_order"] == request["client_endpoints"]
            and result["pins_reconstructed"] == request["campaigns"] * len(ROLES)
            and counts["chat_spans_attributed"] > 0 and counts["chat_spans_with_response_id"] > 0
            and not counts["chat_spans_with_error_status"] and not counts["unreadable_jsonl_lines"],
            "sampled routes or reconstructed placement differ")
    if PROFILES[request["profile"]][1] == "local":
        require(counts["chat_spans_physically_local"] == counts["chat_spans_attributed"]
                and not counts["chat_spans_cross_node"] and not counts["chat_spans_unattributable"],
                "sampled local calls include unidentified or remote destinations")
    elif len(request["hosts"]) > 1:
        require(counts["response_spans_cross_node"] > 0, "missing sampled cross-node response")
    kv_path = out / "kv-capacity.json"
    if not kv_path.exists():  # Original phase archives kept this in the capacity check's working folder.
        kv_path = out / "gate-job/phases/t2p/kv-capacity.json"
    kv = read(kv_path)
    pins = {f"http://{row['host']}:{row['port']}": row["configured_pins_from_actual_placement"]
            for row in result["physical_endpoints"]}
    short = request["profile"] == "c3-global780"
    require(kv["passed"] is True and kv["mode"] == ("short-context experiment" if short else "full context")
            and set(pins) == set(endpoints(request["hosts"])) == set(kv["servers"])
            and all(0 < n <= kv["servers"][url]["pinned_agents"] <= kv["servers"][url]["max_num_seqs"]
                    and (short or n <= kv["servers"][url]["full_context_kv_limit"]) for url, n in pins.items()),
            "actual pins exceed the selected admission policy")
    return counts


def replay(out):
    """Recompute the verdict from immutable inputs, including raw trace files."""
    request = read(out / "request.json")
    result = {"profile": request["profile"], "pass": False}
    result.update(verify_native(out, request))
    result.update(verify_campaigns(out, request))
    result["physical_replicas_with_positive_deltas"] = len(physical_deltas(out, request))
    result["sample_counts"] = verify_routes(out, request)
    result["pass"] = True
    return result


def capacity(job, out, request):
    # Use temporary links to the live fleet, leaving no link to its key in the run.
    with tempfile.TemporaryDirectory(prefix="fusion-kv-") as tmp:
        work = Path(tmp)
        for name in ("fleet", "nodes"):
            (work / name).symlink_to(job / name)
        save(work / "pinned.json", request["pinned"])
        cmd = [sys.executable, str(HERE.parents[1] / "check_kv_capacity.py"), str(work)]
        if request["profile"] == "c3-global780":
            cmd.append("--short-context")
        result = subprocess.run(cmd, timeout=300)
        report = read(work / "kv-capacity.json")
        save(out / "kv-capacity.json", report)
        require(result.returncode == 0 and report["passed"] is True, "insufficient model capacity")


def command(job, out, request, network):
    options = ["--preset", "hundredk"]
    for knob in KNOBS:
        options.extend(["--knobs", knob])
    options += ["--agents", str(request["campaigns"]), "--populations", str(request["populations"]),
                "--workers", str(WORKERS), "--sim", "real", "--llm", "openai",
                "--endpoints-file", str(out / "ep/endpoints"), "--api-key-file", str(job / "fleet/api-key"),
                "--model-wait", "900", "--runtime", "dragon", "--out", str(out / "out")]
    if request["pinned"]["endpoints_mode"] == "local":
        # The head's loopback endpoints cannot report fleet-wide metrics.
        options.append("--no-vllm-metrics")
    return [sys.executable, "-m", "dragon", "-w", "slurm", "-t", "tcp", "-o", "tcp", "--network-prefix", network,
            "-l", "dragon_file=INFO", "-l", "actor_file=INFO", sys.executable, str(HERE), "native", str(out), *options]


def prepare_output(out, request, tmp):
    # A single GPFS counter interleaves worker ordinals across hosts and can
    # overload one GPU. Each host resolves this same link on its own filesystem.
    require(tmp.is_absolute() and (tmp / "mps/pipe").is_dir(), "need the fleet's absolute node-local MPS directory")
    counter = tmp / f"{request['nonce']}-{COUNTER_NAME}"
    require(not counter.exists(), "placement counter already exists")
    (out / "out").mkdir()
    (out / "out" / COUNTER_NAME).symlink_to(counter)
    # The app may copy files next to its endpoints. Isolate these from credentials.
    (out / "ep").mkdir()
    (out / "ep/endpoints").write_text("\n".join(request["client_endpoints"]) + "\n")
    (out / "physical-endpoints").write_text("\n".join(endpoints(request["hosts"])) + "\n")
    save(out / "request.json", request)
    return counter


def supervise(cmd, env, job, out, timeout, stopped):
    with (out / "launcher.log").open("xb") as log:
        proc = subprocess.Popen(cmd, env=env, cwd=out, stdout=log, stderr=subprocess.STDOUT, process_group=0)
        start = time.monotonic()
        offsets = {}
        next_scan = start + 20
        complete_at = None
        abort, teardown = None, False
        try:
            while proc.poll() is None:
                now = time.monotonic()
                if stopped() or (job / "stop-fleet").exists():
                    abort = "stop requested"
                    break
                if (out / "out/run_record.json").is_file() and (out / "native-exit.json").is_file():
                    complete_at = complete_at or now
                    if now - complete_at >= 30:
                        teardown = True
                        break
                elif now - start >= timeout:
                    abort = "native completion timeout"
                    break
                elif now >= next_scan:
                    failed = failed_role(out / "out", offsets)
                    if failed:
                        abort = f"hosted role {failed} failed"
                        break
                    next_scan = now + 20
                time.sleep(0.5)
        finally:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            rc = proc.wait(timeout=5)
    return {"launcher_exit_code": rc, "abort_reason": abort, "stopped": stopped(), "post_record_teardown": teardown}


def run(args, out):
    job = args.job.resolve(strict=True)
    request = plan(job, args.profile)
    require(args.timeout > 0 and (job / "fleet/api-key").stat().st_size > 0, "need timeout and fleet key")
    require(all((job / "nodes" / host / "ready").is_file() for host in request["hosts"]),
            "all fleet nodes must be ready before launch")
    require(args.short_context == (args.profile == "c3-global780"),
            "use --short-context for c3-global780 only, where it is required")
    request.update(job=os.environ["SLURM_JOB_ID"], nonce=secrets.token_hex(16))
    tmp = args.node_tmp or Path((job / "node-tmp.txt").read_text().strip())
    counter = prepare_output(out, request, tmp)
    env = launch_env(tmp, out, request["hosts"])
    cmd = command(job, out, request, args.network_prefix)
    save(out / "command.json", cmd)
    interrupted = False

    def stop(*_):
        nonlocal interrupted
        interrupted = True

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, stop)
    capacity(job, out, request)
    save(out / "physical-before.json", fleet_snapshot(job, request["hosts"]))
    require(not interrupted and not (job / "stop-fleet").exists(), "stopped before Dragon launch")
    post = supervise(cmd, env, job, out, args.timeout, lambda: interrupted)
    post.update({k: request[k] for k in ("nonce", "profile", "job")})
    save(out / "postflight.json", post)
    # Collect both live inputs before potentially expensive offline reduction.
    try:
        save(out / "physical-after.json", fleet_snapshot(job, request["hosts"]))
    finally:
        placement_receipts(out, request["hosts"], counter)
    return replay(out)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action", required=True)
    commands.add_parser("replay").add_argument("out", type=Path)
    launch = commands.add_parser("run")
    for parser in (commands.add_parser("plan"), launch):
        parser.add_argument("job", type=Path)
        parser.add_argument("--profile", choices=PROFILES, required=True)
    launch.add_argument("out", type=Path)
    launch.add_argument("--node-tmp", type=Path)
    launch.add_argument("--network-prefix", default="^bond0$")
    launch.add_argument("--timeout", type=int, default=3600, help="seconds for Dragon to complete")
    launch.add_argument("--short-context", action="store_true", help="allow C3 pins above full-context KV capacity")
    args = cli.parse_args()
    try:
        if args.action == "plan":
            result = plan(args.job, args.profile)
        elif args.action == "replay":
            result = replay(args.out)
        else:
            out = args.out.resolve()
            out.mkdir(mode=0o700, parents=True, exist_ok=False)
            try:
                result = run(args, out)
            except ERRORS as exc:
                result = {"pass": False, "reason": str(exc)}
            save(out / "evidence.json", result)
    except ERRORS as exc:
        result = {"pass": False, "reason": str(exc)}
    print(json.dumps(result, sort_keys=True, indent=2))
    return 0 if result.get("pass", True) else 1


if __name__ == "__main__":
    if sys.argv[1:2] == ["native"]:
        sys.exit(native(Path(sys.argv[2]), sys.argv[3:]))
    sys.exit(main())
