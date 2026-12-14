"""Replay three small launcher directory trees through the offline evidence CLI."""

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from report import discover
from test_evidence import START, get_metrics, logline, snapshot

HERE = Path(__file__).resolve().parent
URLS = ["http://alpha:8100", "http://beta:8100"]


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj) + "\n")


def phase(job, name, offset):
    root = job / "phases" / name
    attempt = root / "attempt1"
    (attempt / "out").mkdir(parents=True)
    (root / "metrics").mkdir()
    start = START + offset
    (attempt / "started_at").write_text(str(start))
    (attempt / "ended_at").write_text(str(start + 4))
    (attempt / "launcher_exit_code").write_text("0")
    for kind, epoch, calls in (("start", start - 1, 0), ("end", start + 4, 10)):
        idle = "\nvllm:num_requests_running 0\nvllm:num_requests_waiting 0"
        snapshot(root / "metrics" / f"phase-{kind}-{epoch}.json.gz", epoch,
                 {url: get_metrics(calls) + idle for url in URLS})
    return attempt


def record(host, first, runtime):
    return dict(status="pass", sim="real", llm="openai", emulated=True, agent_layer="autonmi",
                knobs=dict(agents=dict(first=first, count=1), sim=dict(device="cuda"),
                           llm=dict(model="sample", mode="openai")),
                counts=dict(agents=1, agents_requested=1, agents_failed=0, hosted_agents=5, sims=1,
                            expected_per_agent=dict(sims=1)),
                devices=dict(cuda=1), touch_check=dict(fail={}, fixture=0, **{"pass": 1}), llm_check=dict(fail=[]),
                run=dict(slurm_job_id="101", host=host, miniapp_git=dict(commit="demo")),
                autonmi=dict(runtime=runtime, ok=True, inner_loop_gpus=dict(gpus=[1], workers_placed=1)),
                llm_service=dict(calls=1, served_models=[dict(id="sample")]))


def setup(job):
    (job / "fleet").mkdir(parents=True)
    (job / "fleet/endpoints").write_text("\n".join(URLS))
    (job / "scontrol-job.txt").write_text("JobId=101\n")
    for i, host in enumerate(("alpha", "beta")):
        folder = job / "nodes" / host / "fleet"
        folder.mkdir(parents=True)
        (folder / "endpoints").write_text(URLS[i])
        (folder / "vllm-0.log").write_text("".join(logline(t, START + t, i + 1) for t in range(18)))

    shard = phase(job, "shards", 0)
    pernode = phase(job, "pernode", 6)
    global_run = phase(job, "global", 12)
    for attempt, host, url in ((shard, "beta", URLS[1]), (pernode, "alpha", URLS[0])):
        local = attempt == shard
        selected = attempt / "selected-fleet" if local else attempt
        (selected / "fleet").mkdir(parents=True)
        (selected / "fleet/endpoints").write_text(url)
        save(selected / "pinned.json", dict(campaigns=1, hosted_agents=5, first_campaign=7, pinned_per_server={url: 5}))
        plan = dict(commit="demo", hosts=[host], hosted_agents=5, campaigns=1, sim="real", llm="openai")
        if local:
            plan.update(shards=1, campaigns_per_shard=1, runtime_topology="slurm")
            save(attempt / "dev-plan.json", plan)
            folder = attempt / "out" / host / "shard-0"
            details = dict(endpoint=url, first_campaign=7)
        else:
            plan.update(layout="pernode", nodes=1, campaigns_per_node=1)
            save(attempt / "pernode-plan.json", plan)
            folder = attempt / "out" / host
            details = dict(endpoints=[url], first_campaign_expected=7)
        save(folder / "status.json", dict(details, host=host, exit_code=0, record_status="pass", campaign_count=1))
        save(folder / "run/run_record.json", record(host, 7, "local" if local else "dragon"))
        save(folder / "run/agents.jsonl", dict(agent_id="a7", n_sims=1, best={}))
        save(attempt / "out/run_record.json", dict(status="pass", counts={"agents": 1}, devices={"cuda": 1},
             results_sha256="a" * 64, merged_from=[dict(agents=dict(first=7, count=1), status="pass")]))

    (global_run / "physical-endpoints").write_text("\n".join(URLS))
    save(global_run / "request.json", dict(client_endpoints=["http://127.0.0.1:8100"], pinned=dict(
        campaigns=1, hosted_agents=5, endpoints_mode="local", pinned_per_server=dict.fromkeys(URLS, 5))))
    save(global_run / "out/run_record.json", record("alpha", 0, "dragon"))
    save(global_run / "out/agents.jsonl", dict(agent_id="a0", n_sims=1, best={}))
    save(global_run / "evidence.json", {"pass": True})
    return shard, pernode, global_run


def check(job, out):
    shard, pernode, global_run = setup(job)
    call = [sys.executable, str(HERE / "report.py"), str(job), "--out", str(out), "--workers", "1",
            "--require-native", "--verify-solver-activity", "--verify-routes"]
    subprocess.run(call, check=True)
    report = json.loads((out / "report.json").read_text())
    assert not report["discovery_notes"], report["discovery_notes"]
    windows = {row["metadata"]["phase"]: row for row in report["windows"]}
    for name, peak in (("shards", 2), ("pernode", 1), ("global", 3)):
        row = windows[name]
        meta = row["metadata"]
        assert meta["slurm_allocation_id"] == "101"
        assert meta["sizing"]["pins_min_max"] == [5, 5]
        assert row["native_decode"]["peak"]["generation_requests_per_step"] == peak
        assert row["queue_and_rates"]["finished_requests"] == (20 if name == "global" else 10)
        if name == "global":
            assert meta["sizing"]["endpoints_mode"] == "local" and meta["global_runtime"]["pass"]
        else:
            assert meta["original_shard_audit"]["all_campaigns_verified_complete"], meta
        assert row["workload_attribution_verified"], row

    # A base checkpoint may say pass even while the AUTONMI verdict is missing.
    for folder in (shard / "out/beta/shard-0/run", pernode / "out/alpha/run", global_run / "out"):
        (folder / "run_record.json").rename(folder / "run_record.partial.json")
    subprocess.run([*call, "--recover-merge"], check=True)
    for row in json.loads((out / "report.json").read_text())["windows"]:
        assert not row["workload_attribution_verified"] and not row["eligible_for_clean_ranking"]
        meta = row["metadata"]
        if meta["phase"] == "global":
            assert meta["record"]["status"] == "incomplete" and meta["record"]["reported_status"] == "pass"
        else:
            audit = meta["original_shard_audit"]
            assert audit["shard_status_counts"] == {"incomplete": 1}
            assert not audit["all_campaigns_verified_complete"] and "offline_native_merge" not in audit

    # A published record takes precedence during the brief overlap with a checkpoint.
    save(global_run / "out/run_record.json", record("alpha", 0, "dragon"))
    loaded, _ = discover(job, URLS, out, False, False)
    global_meta = next(w["metadata"] for w in loaded if w["id"] == "global/attempt1")
    assert global_meta["record"]["status"] == "pass"

    # Older captures put the immutable inventory beside the attempt directory.
    selected = shard / "selected-fleet"
    (selected / "fleet/endpoints").rename(shard.parent / "physical-endpoints.txt")
    (selected / "pinned.json").rename(shard.parent / "pinned.json")
    legacy, _ = discover(job, URLS, out, False, False)
    window = next(w for w in legacy if w["id"] == "shards/attempt1")
    assert window["endpoints"] == URLS[1:]
    assert window["metadata"]["sizing"]["pins_min_max"] == [5, 5]


if __name__ == "__main__":
    os.environ["TZ"] = "America/New_York"
    time.tzset()
    with TemporaryDirectory() as tmp:
        check(Path(tmp) / "job", Path(tmp) / "out")
    print("Three launcher layouts, selected endpoints, boundary counters and partial records passed.")
