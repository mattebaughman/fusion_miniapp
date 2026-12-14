"""Audit local miniapp shards and the optional cross-node Dragon control plane from original artifacts."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import tempfile

from outcomes import campaign_outcomes, FIELDS
from urllib.parse import urlsplit

BASE = Path(__file__).resolve().parent
CHECKOUT = BASE.parents[2]


def read(path):
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected object")
    return data


def placement(path, hosts):
    events = {kind: [] for kind in ("ready", "release", "launched", "finished")}
    errors = []
    try:
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                event = row["event"]
                if event == "error":
                    errors.append(f"{row.get('host')} reported {row.get('cause')}")
                elif event not in events:
                    errors.append(f"unrecognized Dragon event {event}")
                else:
                    if event == "release":
                        if sorted(row["hosts"]) != sorted(hosts) or set(events["ready"]) != hosts:
                            errors.append("release occurred without a ready receipt on every requested host")
                        events[event].append("release")
                    else:
                        h = row["host"]
                        if h not in hosts or h in events[event]:
                            errors.append(f"unexpected or duplicate {event} receipt for {h}")
                        if event == "ready" and row.get("machine") != h:
                            errors.append(f"wrong physical placement for {h}")
                        if event == "launched" and not events["release"]:
                            errors.append(f"{h} launched before release")
                        if event == "finished" and (h not in events["launched"] or row.get("rc") != 0):
                            errors.append(f"{h} lacks a successful post-launch supervisor exit")
                        events[event].append(h)
    except (ValueError, KeyError, TypeError, OSError) as e:
        errors.append(str(e))
    if any(set(events[k]) != hosts for k in ("ready", "launched", "finished")) or len(events["release"]) != 1:
        errors.append("required ready, release, launched and finished events incomplete")
    return {"path": str(path), "verified": not errors, "expected_hosts": sorted(hosts),
            "event_counts": {k: len(v) for k,v in events.items()}, "errors": errors}


def recover(attempt, plan, sources, out):
    # Never execute a path supplied by the run. The native merger checks source
    # revisions, knobs, ranges and row digests. Use the active Python and this tree.
    checkout = CHECKOUT
    root = out / "recovered" / hashlib.sha256(str(attempt).encode()).hexdigest()[:16]
    root.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    for folder in sources:
        for name in ("run_record.json", "agents.jsonl"):
            path = folder / name
            if path.is_file():
                st = path.stat()
                digest.update(str((str(path), st.st_size, st.st_mtime_ns)).encode())
    identifier = digest.hexdigest()
    dest = root / ("v2-" + identifier)
    record = dest / "run_record.json"
    if not record.is_file():
        log_path = root / (identifier+".log")
        with tempfile.TemporaryDirectory(dir=root) as temp, log_path.open("w") as log:
            stage = Path(temp) / "merged"
            command = [sys.executable, "-m", "fusion_miniapp.merge_records", *map(str,sources), "--out",str(stage)]
            try:
                budget = min(1800 if os.environ.get("FUSION_EVIDENCE_RECOVERY") else 420,
                             int(float(os.environ.get("FUSION_EVIDENCE_REDUCE_UNTIL",time.time()+480))-time.time()))
                if budget < 10:
                    return {"status":"deferred", "reason":"CPU job nearing its analysis deadline"}
                result = subprocess.run(command,cwd=checkout,stdout=log,stderr=subprocess.STDOUT,timeout=budget,
                         env={**os.environ,"PYTHONPATH":str(checkout/"src"),"PYTHONNOUSERSITE":"1","OMP_NUM_THREADS":"1"})
            except subprocess.TimeoutExpired as e:
                return {"status":"deferred","reason":str(e),"log":str(log_path)}
            except OSError as e:
                return {"status":"unsuccessful","reason":str(e),"log":str(log_path)}
            if result.returncode:
                return {"status":"unsuccessful","exit_code":result.returncode,"log":str(log_path)}
            read(stage/"run_record.json")
            stage.rename(dest)
    m = read(record)
    return {"status": "recovered", "application_status": m.get("status"), "merged_sources": len(m.get("merged_from", [])),
            "path": str(record), "results_sha256": m.get("results_sha256")}


def audit(attempt, plan, pinned, urls, out, recover_merge, allocation=None):
    nodewise = plan.get("layout") == "pernode"
    n = plan.get("nodes" if nodewise else "shards")
    per = plan.get("campaigns_per_node" if nodewise else "campaigns_per_shard")
    first = pinned.get("first_campaign", 0)
    errors = []
    hosts = {urlsplit(url).hostname for url in urls}
    verdict = {"plan": {k: plan.get(k) for k in ("stack","branch","runtime_topology","commit","shards","campaigns",
                                                 "hosted_agents","campaigns_per_shard","workers_per_population","sim","llm","preset","nodes","dmode","wheel","layout")},
               "expected_shards": n, "issues": errors}
    topo = plan.get("runtime_topology")
    if "dragon" in str(topo).lower() or (attempt / "dragon-placement.jsonl").exists():
        verdict["dragon_placement"] = placement(attempt/"dragon-placement.jsonl", hosts)
    if (nodewise and (set(plan.get("hosts", [])) != hosts or len(plan.get("hosts",[])) != len(hosts))
            or type(n) is not int or n != (len(hosts) if nodewise else len(urls)) or type(per) is not int or per <= 0
            or type(first) is not int or n*per != plan.get("campaigns") or pinned.get("campaigns") != n*per
            or pinned.get("hosted_agents") != plan.get("hosted_agents") or len(set(urls)) != len(urls)
            or not isinstance(pinned.get("pinned_per_server"), dict)
            or set(pinned["pinned_per_server"]) != set(urls)):
        errors.append("plan, phase pins and endpoint counts are inconsistent")
        verdict["all_campaigns_verified_complete"] = False
        return verdict
    status = Counter()
    devices = Counter()
    totals = Counter()
    campaign_totals = Counter()
    row_checks = 0
    frameworks = Counter()
    app_revisions = set()
    model_ids = set()
    backend_names = set()
    runtime_names = set()
    expected = set()
    local = Counter()
    sources = []
    valid_records = 0
    requested_cuda = 0
    cuda_workers = 0
    touched_cuda = 0
    job_ids = set()
    shard_rows = []
    launches = ([(host, [u for u in urls if urlsplit(u).hostname == host]) for host in plan["hosts"]]
                if nodewise else [(urlsplit(u).hostname, [u]) for u in urls])
    for idx, (host, endpoints) in enumerate(launches):
        url = endpoints[0]
        slot = local[host]
        local[host] += 1
        shard = attempt / "out" / host
        if not nodewise:
            shard = shard / f"shard-{slot}"
        expected.add(shard)
        row = {"host": host, "slot": slot, "endpoints": endpoints}
        shard_rows.append(row)
        try:
            try:
                proc = read(shard / "status.json")
            except (OSError, ValueError):
                proc = {}
            final = shard / "run/run_record.json"
            checkpoint = shard / "run/run_record.partial.json"
            if not final.is_file() and checkpoint.is_file():
                status["incomplete"] += 1
                row.update(record_kind="partial", status="incomplete", source=str(checkpoint))
                errors.append(f"{host}/{shard.name}: incomplete run_record.partial.json, missing final verdict")
                row["reported_status"] = read(checkpoint).get("status")
                continue  # A checkpoint cannot participate in native merge recovery.
            rec = read(final)
            status[rec.get("status","unknown")] += 1
            row["status"] = rec.get("status")
            sources.append(shard/"run")
            counts = rec["counts"]
            outcomes = campaign_outcomes(rec,shard/"run",out/"row-evidence")
            row["campaign_outcomes"] = outcomes
            if outcomes.get("consistent") is True:
                row_checks += 1
            for k in FIELDS:
                if type(outcomes.get(k)) is int:
                    campaign_totals[k] += outcomes[k]
            knobs = rec["knobs"]
            autonmi = rec.get("autonmi") or {}
            raw_devices = rec["devices"]
            mode = rec.get("status")
            workloads = rec["llm_service"]
            build = rec["run"]["miniapp_git"]["commit"]
            framework = (autonmi.get("framework_commit") or {}).get("commit")
            runtime = autonmi.get("runtime")
            if not runtime:
                layer_runtimes = {r.get("runtime") for r in (rec.get("layer_stats") or []) if isinstance(r,dict)}
                campaign = shard/"run/campaign.json"
                configured = (read(campaign).get("config") or {}).get("runtime") if campaign.is_file() else None
                if configured and layer_runtimes == {configured}:
                    runtime = configured
                    row["runtime_source"] = "original population layers and campaign configuration"
            if runtime:
                runtime_names.add(runtime)
            job_ids.add(str(rec["run"].get("slurm_job_id", "")))
            app_revisions.add(build)
            frameworks[str(framework) if framework else "unrecorded"] += 1
            model_ids.add(knobs["llm"]["model"])
            backend_names.update(rec["run"].get("backends") or [])
            checks = {
                "shard host/endpoint": proc.get("host") == host and rec["run"]["host"].split(".")[0] == host and (proc.get("endpoints") == endpoints if nodewise else proc.get("endpoint") == url),
                "contiguous unique ID range": knobs["agents"].get("first",0) == proc.get("first_campaign_expected" if nodewise else "first_campaign") == first + idx*per,
                "campaign count": knobs["agents"]["count"] == proc.get("campaign_count") == counts["agents_requested"] == per,
                "pinned agents": counts.get("hosted_agents") == sum(pinned["pinned_per_server"][u] for u in endpoints),
                "miniapp revision": build == plan.get("commit"),
                "application type": rec["agent_layer"] == "autonmi" and rec["emulated"] is True,
                "real CUDA workload": rec["sim"] == plan["sim"] == "real" and knobs["sim"]["device"] == "cuda",
                "live model": rec["llm"] == plan["llm"] == "openai" and knobs["llm"]["mode"] == "openai"
                    and any(isinstance(model,dict) and model.get("id") == knobs["llm"]["model"]
                        for model in workloads.get("served_models", [])),
                "native AUTONMI workload summary": bool(autonmi),
                "application runtime": runtime == ("dragon" if nodewise else "local"),
                "source record status": mode == proc.get("record_status") and mode in {"pass","fail","interrupted"},
                "returned campaign counts": type(counts["agents"]) is int and 0 <= counts["agents"] <= per,
                "source campaign outcome rows": outcomes.get("consistent") is True,
            }
            if checks["real CUDA workload"]:
                requested_cuda += 1
            worker_gpus = autonmi.get("inner_loop_gpus") or {}
            if worker_gpus.get("gpus") and type(worker_gpus.get("workers_placed")) is int and worker_gpus["workers_placed"] > 0:
                cuda_workers += 1
                row["gpu_workers_placed"] = worker_gpus["workers_placed"]
                row["worker_gpus"] = worker_gpus["gpus"]
            if raw_devices.get("cuda",0):
                touched_cuda += 1
            for k,v in raw_devices.items():
                if type(v) is not int or v < 0:
                    raise ValueError(f"invalid device evidence {k}")
                devices[k] += v
            tasks = autonmi.get("telemetry", {}).get("tasks") or {}
            real_completed = counts["sims"]
            if mode == "pass":
                checks.update({"successful process": proc.get("exit_code") == 0, "complete campaigns": outcomes.get("successful") == per and outcomes.get("failed") == 0,
                    "successful sources": autonmi.get("ok") is True and not autonmi.get("failed_checks")
                        and rec["touch_check"]["fail"] == {} and rec["llm_check"]["fail"] == [] and counts["agents_failed"] == 0,
                    "CUDA evaluations": real_completed > 0 and raw_devices.get("cuda") == real_completed
                        and sum(raw_devices.values()) == real_completed and rec["touch_check"]["fixture"] == 0
                        and rec["touch_check"]["pass"] == real_completed,
                    "live model calls": workloads.get("calls",0) > 0,
                    "complete evaluation workload": real_completed == counts["expected_per_agent"]["sims"] * per,
                    "source campaign rows": (shard/'run/agents.jsonl').is_file()})
            if mode == "pass":
                checks["GPU worker placement"] = bool(row.get("gpu_workers_placed"))
                checks["complete task state"] = all(tasks.get(k, 0) == 0 for k in ("failed","canceled","abandoned","not_submitted"))
            failures = [key for key,ok in checks.items() if not ok]
            if failures:
                errors.append(f"{host}/{shard.name}: " + ", ".join(failures))
            else:
                valid_records += 1
            row.update(successful_campaigns=outcomes.get("successful"),cuda_simulations=raw_devices.get("cuda",0),
                       evaluations=real_completed,validation_errors=failures)
            totals["campaigns_returned_in_source_records"] += counts["agents"]
            totals["campaigns_successful_in_source_records"] += outcomes.get("successful") or 0
            totals["campaigns_failed_in_source_records"] += outcomes.get("failed") or 0
            totals["sims_in_finished_campaigns"] += real_completed
            totals["model_calls_observed"] += workloads.get("calls") or 0
            totals["model_call_errors"] += workloads.get("errors") or 0
            if type(tasks.get("completed")) is int:
                totals["tasks_completed_including_unfinished_campaigns"] += tasks["completed"]
            if type(tasks.get("failed")) is int:
                totals["failed_tasks"] += tasks["failed"]
        except (ValueError, KeyError, TypeError, AttributeError, OSError) as e:
            errors.append(f"{host}/{shard.name}: {e}")
    actual = set(f.parent for f in attempt.glob("out/*/status.json")) if nodewise else set(attempt.glob("out/*/shard-*"))
    extras = actual - expected
    if extras:
        errors.append(f"unexpected shard directories: {sorted(map(str,extras))}")
    if allocation and job_ids != {str(allocation)}:
        errors.append(f"source Slurm allocations {sorted(job_ids)} differ from expected {allocation}")
    if len(job_ids) != 1 or not all(j.isdigit() for j in job_ids):
        errors.append("source Slurm allocation identities missing or inconsistent")
    if len(set(frameworks) - {"unrecorded"}) > 1 or len(model_ids) != 1 or len(app_revisions) != 1:
        errors.append("missing or inconsistent model, application or framework revisions")
    if verdict.get("dragon_placement") and not verdict["dragon_placement"]["verified"]:
        errors.append("incomplete or inconsistent Dragon placement receipts")
    stack = plan.get("stack")
    if stack in ("tag","main"):
        env_path = plan.get("venv", "")
        manifest = attempt/"provenance/autonmi-provenance.json"
        try:
            package = read(manifest)
            packaged_venv = package["venv"]
            if env_path == packaged_venv:
                ext = {"source":str(manifest),"package_venv":packaged_venv,"phase_venv":env_path,"version":package.get("version"),
                       "packaged_git_commit":package["autonmi_git_commit"]}
                if env_path.endswith("-vcs"):
                    direct_snapshot = attempt/"provenance/autonmi-direct-url.json"
                    urls_meta = [direct_snapshot] if direct_snapshot.is_file() else []
                    if urls_meta:
                        ext["installed_vcs_source"] = str(urls_meta[0])
                        direct = read(urls_meta[0])
                        ext["installed_vcs_commit"] = (direct.get("vcs_info") or {}).get("commit_id")
                verdict["external_framework_provenance"] = ext
                for revision in set(frameworks)-{"unrecorded"}:
                    if revision != ext["packaged_git_commit"]:
                        errors.append("native-record framework revision disagrees with staged installation manifest")
                if ext.get("installed_vcs_commit") and ext["installed_vcs_commit"] != ext["packaged_git_commit"]:
                    errors.append("installed AUTONMI direct_url commit disagrees with staged installation manifest")
        except (ValueError,KeyError,TypeError,OSError) as e:
            verdict["external_framework_provenance"] = {"status":"unavailable","reason":str(e)}
    complete = (not errors and valid_records == n and status == {"pass": n}
                and totals["campaigns_successful_in_source_records"] == plan["campaigns"])
    verdict["campaign_outcomes"] = {k:campaign_totals[k] if sources else None for k in FIELDS}
    verdict["campaign_outcomes"].update(requested=plan["campaigns"],
        unreturned=(plan["campaigns"]-campaign_totals["returned"] if len(sources)==n and row_checks==n else None),
        rows_from_shards=len(sources), expected_shards=n, row_evidence_complete=row_checks==n, consistent=row_checks==n)
    verdict.update(records_read=sum(status.values()), shard_status_counts=dict(status), valid_records=valid_records,
                   workload_runtimes=sorted(runtime_names), workload_backends=sorted(backend_names),
                   framework_revisions=sorted(set(frameworks)-{"unrecorded"}), native_framework_revision_counts=dict(frameworks), app_revisions=sorted(app_revisions, key=str), models=sorted(model_ids, key=str),
                   cuda_configured_shards=requested_cuda, shards_with_gpu_worker_placement=cuda_workers,
                   shards_with_recorded_cuda_simulations=touched_cuda, source_slurm_ids=sorted(job_ids),
                   devices=dict(devices), observed_totals=dict(totals), all_campaigns_verified_complete=complete, shards=shard_rows)
    inline = attempt / "out/run_record.json"
    inline_valid = False
    if inline.is_file():
        try:
            merged = read(inline)
            refs = merged["merged_from"]
            coverage = sorted((r["agents"].get("first",0), r["agents"]["count"]) for r in refs)
            checks_digest = (not complete or (isinstance(merged.get("results_sha256"), str) and len(merged["results_sha256"]) == 64
                and merged.get("counts", {}).get("agents") == totals["campaigns_successful_in_source_records"]
                and merged.get("devices") == dict(devices) and merged.get("status") == "pass"))
            inline_valid = (checks_digest and coverage == [(first + idx*per, per) for idx in range(n)]
                and Counter(r["status"] for r in refs) == status and len(sources) == n and not errors)
        except (ValueError, OSError, TypeError, KeyError, AttributeError):
            pass
    verdict["inline_merge"] = "verified provenance" if inline_valid else "missing or inconsistent provenance"
    if recover_merge and not inline_valid and len(sources) == n and valid_records == n and not errors:
        verdict["offline_native_merge"] = recover(attempt, plan, sources, out)
    merged = verdict.get("offline_native_merge") or {}
    validated = inline_valid or (merged.get("status") == "recovered" and merged.get("application_status") == "pass"
                                 and merged.get("merged_sources") == n and bool(merged.get("results_sha256")))
    verdict["all_source_records_report_complete"] = complete
    verdict["all_campaigns_verified_complete"] = bool(complete and validated)
    if complete and not validated:
        errors.append("source records report completion but no native merged result with validated campaign rows is available")
    return verdict
