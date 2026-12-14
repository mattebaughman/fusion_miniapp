#!/usr/bin/env python3
"""Report phase-scoped GPU decode concurrency and queue evidence from a StellarAI allocation."""

import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import hashlib
import json
import math
import os
import re
from pathlib import Path
import statistics
import sys
import tempfile
import time

from metrics import interior_snapshots, metrics_report
from attribution import clock_quality, phase_sequence, separation
from native import host_index, host_phase
from outcomes import campaign_outcomes
from shards import audit
from routing import verify as verify_routes
from solver import survey as solver_activity


def read_text(path):
    return path.read_text().strip() if path.is_file() else None


def single_file(folder, pattern):
    paths = sorted(folder.glob(pattern))
    return str(paths[0]) if len(paths) == 1 else None


def optional_json(path, notes):
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text())
        if not isinstance(data, dict):
            raise ValueError("expected a JSON object")
        return data
    except (ValueError, OSError) as exc:
        notes.append(f"{path}: {exc}")
        return {}


def client_observations(attempt, record, requested, notes):
    """Bound all-live periods by consecutive fresh client observations at both ends."""
    points = []
    progress = attempt / "progress.jsonl"
    source = None
    if progress.is_file():
        try:
            with progress.open() as stream:
                for line in stream:
                    row = json.loads(line)
                    if row.get("after_stop"):
                        continue
                    t = row.get("t")
                    if type(t) not in (float, int):
                        continue
                    live = row.get("agents_live")
                    if row.get("shards") and row.get("shards_fresh") != row.get("shards"):
                        live = None
                    points.append((t, live))
            source = "timestamped tickers with every shard fresh"
        except (ValueError, OSError) as e:
            notes.append(f"{progress}: {e}")
    if not points and not record.get("merged_from"):
        live = (record.get("speed") or {}).get("live") or {}
        if isinstance(live, dict):
            fields = live.get("fields") or []
            if "agents_live" in fields and "t_s" in fields and isinstance(live.get("t0"), (float, int)):
                ti, vi = fields.index("t_s"), fields.index("agents_live")
                for row in live.get("series") or []:
                    if isinstance(row, list) and len(row) > max(ti, vi) and type(row[ti]) in (int, float):
                        points.append((live["t0"] + row[ti], row[vi]))
                source = "application head time series"
    values = [v for t, v in points if type(v) in (int,float)]
    if not values:
        return {}
    result = {"peak": max(values), "valid_samples": len(values), "last_observed_epoch":max(t for t,v in points if type(v) in (float,int)), "source": source, "intervals": []}
    if not requested or len(points) < 2:
        return result
    diffs = [b[0] - a[0] for a, b in zip(points, points[1:])]
    if any(d <= 0 or not math.isfinite(d) for d in diffs):
        notes.append(f"{attempt}: skipped all-live interval analysis because client timestamps are nonmonotonic")
        return result
    bound = 2.5 * statistics.median(diffs)
    result["max_allowed_tick_gap_s"] = bound
    periods = result["intervals"]
    for a,b in zip(points, points[1:]):
        if a[1] == b[1] == requested and b[0] - a[0] <= bound:
            if periods and a[0] == periods[-1][1]:
                periods[-1][1] = b[0]
            else:
                periods.append([a[0], b[0]])
    return result


def attempt_inputs(attempt, phase, fallback_urls, notes):
    """Prefer immutable per-attempt physical inventories over shared or loopback URLs."""
    # The single-runtime launcher may expose identical loopback addresses on
    # several nodes. Only its physical list names every GPU exactly once.
    physical = attempt / "physical-endpoints"
    selected = attempt / "selected-fleet"
    if physical.is_file():
        request = optional_json(attempt / "request.json", notes)
        pins = request.get("pinned") or {}
        if not isinstance(pins, dict):
            notes.append(f"{attempt}: invalid request pinning")
            pins = {}
        return physical.read_text().split(), str(physical), pins
    for base in (selected, attempt):
        marker = base / "fleet/endpoints"
        pins = base / "pinned.json"
        if marker.is_file() and (base == selected or pins.is_file() or (attempt / "pernode-plan.json").is_file()):
            return marker.read_text().split(), str(marker), optional_json(pins, notes)

    # Legacy suites share a phase inventory across attempts. A fleet symlink
    # could point at a later selection after quarantine or server restarts.
    physical = phase / "physical-endpoints.txt"
    marker = phase / "fleet/endpoints"
    pinned = optional_json(phase / "pinned.json", notes)
    if physical.is_file():
        return physical.read_text().split(), str(physical), pinned
    urls = marker.read_text().split() if marker.is_file() else fallback_urls
    source = str(marker) if marker.is_file() else "allocation node inventories"
    if (phase / "fleet").is_symlink() and isinstance(pinned.get("pinned_per_server"), dict):
        pin_urls = list(pinned["pinned_per_server"])
        if pin_urls and set(pin_urls) <= set(fallback_urls) and set(pin_urls) != set(urls):
            snapshot = single_file(phase / "metrics", "phase-start-*.json.gz")
            if snapshot:
                from metrics import read_snapshot
                try:
                    snap_urls = list(read_snapshot(snapshot)[2])
                    if set(snap_urls) == set(pin_urls):
                        pin_urls = snap_urls
                except (OSError, ValueError, KeyError, EOFError):
                    pass
            urls, source = pin_urls, str(phase / "pinned.json")
    return urls, source, pinned


def discover(job, fallback_urls, out, recover_merge, routes, terminal_end=None):
    windows, notes = [], []
    control = read_text(job/"scontrol-job.txt") or ""
    id_match = re.search(r"\bJobId=(\d+)\b", control)
    allocation = id_match[1] if id_match else None
    phases = sorted(p for p in (job / "phases").glob("*") if p.is_dir())
    starts = []
    for phase in phases or [job]:
        for marker in phase.glob("attempt[0-9]*/started_at"):
            try:
                started = float(marker.read_text())
                if math.isfinite(started):
                    starts.append(started)
            except (OSError,ValueError):
                continue
    for phase in phases or [job]:
        attempts = sorted(phase.glob("attempt[0-9]*"))
        if not attempts:
            notes.append(f"{phase}: no attempts")
        for attempt in attempts:
            try:
                start = float((attempt / "started_at").read_text())
            except (OSError, ValueError) as error:
                notes.append(f"{attempt}: {error}")
                continue
            bound = "actual attempt end"
            try:
                end = float((attempt / "ended_at").read_text())
                if not math.isfinite(start) or not math.isfinite(end) or end<=start:
                    raise ValueError("invalid recorded attempt bounds")
            except (ValueError, OSError) as error:
                upper = [(t,"next recorded attempt start") for t in starts if t>start]
                if terminal_end is not None and terminal_end>start:
                    upper.append((terminal_end,"terminal Slurm allocation end"))
                if not upper:
                    notes.append(f"{attempt}: no usable upper bound after {error}")
                    continue
                end, bound = min(upper)
                notes.append(f"{attempt}: missing or invalid ended_at, interval is right-censored and excluded from clean rankings")
            try:
                urls, source, pinned = attempt_inputs(attempt, phase, fallback_urls, notes)
            except OSError as error:
                notes.append(f"{attempt}: unreadable endpoint manifest: {error}")
                continue
            if not urls or len(set(urls)) != len(urls) or not set(urls) <= set(fallback_urls):
                notes.append(f"{attempt}: missing, duplicate or unknown physical endpoints")
                continue
            metadata = {"phase": phase.name, "attempt": attempt.name,
                        "plan": read_text(phase / "plan-line.txt"), "run_path": str(attempt),
                        "launcher_exit_code": read_text(attempt / "launcher_exit_code"), "slurm_allocation_id": allocation}
            selected = {"cmd","stack","wheel","venv","ep","dnodes","dmode","cps","ppn","pops","workers","hostlist","hosts","servers","sim"}
            fields = {}
            for line in (read_text(phase / "resolved.txt") or "").splitlines():
                key, _, value = line.partition("=")
                if key in selected:
                    fields[key] = value
            if fields:
                metadata["resolved"] = fields
            metadata["physical_endpoint_source"] = source
            metadata["sizing"] = {k: pinned[k] for k in ("campaigns", "hosted_agents", "servers",
                                                        "max_num_seqs", "streams", "roles", "endpoints_mode") if k in pinned}
            if isinstance(pinned.get("pinned_per_server"), dict) and pinned["pinned_per_server"]:
                counts = pinned["pinned_per_server"]
                if set(counts) != set(urls) or not all(type(n) is int and n >= 0 for n in counts.values()):
                    notes.append(f"{attempt}: invalid pin counts or inconsistent endpoint identities")
                    metadata["pinning_inconsistent"] = True
                else:
                    metadata["sizing"]["pins_min_max"] = [min(counts.values()), max(counts.values())]
            elif (attempt / "physical-endpoints").is_file():
                notes.append(f"{attempt}: missing physical endpoint pin map in request.json")
                metadata["pinning_inconsistent"] = True
            path = attempt / "out/run_record.json"
            partial = not path.is_file() and (attempt / "out/run_record.partial.json").is_file()
            if partial:
                path = attempt / "out/run_record.partial.json"
                notes.append(f"{path}: incomplete application checkpoint, awaiting final verdict")
            record = optional_json(path, notes)
            metadata["record"] = {k: record[k] for k in ("status", "sim", "llm", "emulated", "devices")
                                  if k in record}
            if partial:
                metadata["record"].update(status="incomplete", reported_status=record.get("status"),
                                          record_kind="partial", source=str(path))
            if (attempt / "physical-endpoints").is_file():
                result = optional_json(attempt / "evidence.json", notes)
                metadata["global_runtime"] = {k: result[k] for k in ("pass", "reason", "profile", "topology",
                                                "physical_replicas_with_positive_deltas") if k in result}
            service = record.get("llm_service") or {}
            if isinstance(service,dict):
                metadata["record"]["client_llm_service"] = {k:service[k] for k in
                    ("calls","errors","retries","tokens","finish_reasons") if k in service}
            metadata["phase_attempt_count"] = len(attempts)
            metadata["record"]["counts"] = {k: record["counts"][k] for k in
                ("campaigns", "agents", "agents_requested", "hosted_agents", "agents_failed", "llm_calls", "sims")
                if k in (record.get("counts") or {})}
            if record and not partial and not record.get("merged_from"):
                metadata["campaign_outcomes"] = campaign_outcomes(record,attempt/"out",out/"row-evidence")
            if run := record.get("run"):
                metadata["record"]["miniapp_git"] = run.get("miniapp_git")
                metadata["record"]["backends"] = run.get("backends")
                metadata["record"]["slurm_job_id"] = run.get("slurm_job_id")
            autonomy = record.get("autonmi") or {}
            if isinstance(autonomy, dict):
                metadata["record"]["runtime"] = autonomy.get("runtime")
                metadata["record"]["framework_commit"] = autonomy.get("framework_commit")
            client = client_observations(attempt, record, pinned.get("hosted_agents"), notes)
            if bound != "actual attempt end" and client and start < client.get("last_observed_epoch",0) < end:
                end, bound = client["last_observed_epoch"], "last valid application observation"
            metadata["end_boundary"] = bound
            if client:
                metadata["observed_live_agents_peak"] = client["peak"]
                metadata["client_observations"] = client
            dev = optional_json(attempt / "dev-plan.json", notes)
            metadata["shards"] = {k: dev[k] for k in ("branch", "commit", "shards", "paced", "stack", "runtime_topology") if k in dev}
            pernode = optional_json(attempt / "pernode-plan.json", notes)
            if pernode:
                metadata["pernode_plan"] = {k: pernode.get(k) for k in ("layout","nodes","dmode","wheel","commit")}
            if dev or pernode:
                metadata["original_shard_audit"] = audit(attempt, dev or pernode, pinned, urls, out, recover_merge, allocation)
            if pernode:
                summary = optional_json(attempt / "pernode_summary.json", notes)
                metadata["pernode_summary"] = {k: summary[k] for k in ("records_complete", "records_partial",
                    "hosts_without_record", "complete", "merge", "verified_rows", "all_passed") if k in summary}
            summary = optional_json(attempt / "dev_summary.json", notes)
            if summary:
                metadata["shard_workload"] = {k: summary[k] for k in ("agents_started",
                    "evaluations_completed", "model_calls_completed", "model_call_errors", "complete", "records", "shards_expected",
                    "shards_found", "record_status", "totals_over_available_records") if k in summary}
                metadata["shard_workload"]["legacy_collector_returned_rows"] = summary.get("completed_campaigns")
                progress = summary.get("progress") or {}
                peak = progress.get("peak_live_agents", progress.get("agents_live_peak"))
                if not client and isinstance(peak, (int, float)):
                    metadata["observed_live_agents_peak"] = peak
                metadata["all_live_seconds"] = progress.get("all_live_s")
            if routes:
                node_shards = (metadata.get("original_shard_audit") or {}).get("shards",[]) if pernode else None
                checks = verify_routes(attempt, urls, out, node_shards)
                if checks:
                    metadata["routing_evidence"] = checks
            window = {"id": f"{phase.name}/{attempt.name}", "start": start, "end": end,
                      "endpoints": urls, "metadata": metadata}
            if len(attempts) == 1:
                window.update(start_snapshot=single_file(phase / "metrics", "phase-start-*.json.gz"),
                              end_snapshot=single_file(phase / "metrics", "phase-end-*.json.gz"))
            windows.append(window)
    return windows, notes


def validate(windows, default_urls, base):
    labels = set()
    for window in windows:
        name = window["id"]
        if not isinstance(name, str) or not name or name in labels or any(c in name for c in "\t\n\r"):
            raise ValueError(f"invalid or duplicate window id: {name!r}")
        labels.add(name)
        for key in ("start", "end"):
            window[key] = float(window[key])
        if not all(math.isfinite(window[k]) for k in ("start", "end")) or window["start"] >= window["end"]:
            raise ValueError(f"{name}: invalid bounds")
        urls = window.get("endpoints", default_urls)
        if isinstance(urls, str):
            urls = (base / urls).read_text().split()
        if (not isinstance(urls, list) or not urls or len(set(urls)) != len(urls)
                or not all(isinstance(url, str) for url in urls) or not set(urls) <= set(default_urls)):
            raise ValueError(f"{name}: expected a nonempty, unique subset of the job endpoint manifest")
        window["endpoints"] = urls
        for key in ("start_snapshot", "end_snapshot"):
            if window.get(key):
                window[key] = str((base / window[key]).resolve())
    if not windows:
        raise ValueError("no complete measurement windows; provide --manifest if this job uses a custom layout")


def quantile(values, p):
    position = (len(values) - 1) * p
    lo, hi = math.floor(position), math.ceil(position)
    return values[lo] + (position - lo) * (values[hi] - values[lo])


def best_sustained(series, length):
    recent = deque()
    rolling = 0
    best = None
    last = None
    for second, value in series:
        if last != second - 1:
            recent.clear()
            rolling = 0
        last = second
        recent.append(value)
        rolling += value
        if len(recent) > length:
            rolling -= recent.popleft()
        if len(recent) == length and (best is None or rolling > best[0]):
            best = rolling, second - length + 1
    return {"mean": best[0] / length, "start_epoch": best[1]} if best else None


def phase_report(window, hosts, path, writer, job, native_only=False, positive_epochs=None):
    lower, upper = math.ceil(window["start"]), math.floor(window["end"])
    endpoints = set(window["endpoints"])
    count = len(endpoints)
    bins = {}
    per_gpu = {}
    for host, urls in hosts.items():
        selected = endpoints.intersection(urls)
        if not selected:
            continue
        by_second, gpu = host_phase(path / f"{host}.sqlite", selected, lower, upper)
        per_gpu.update(gpu)
        for second, row in by_second.items():
            if second in bins:
                left = bins[second]
                left[0] += row[0]
                left[1] += row[1]
                left[2] = min(left[2], row[2])
                left[3] = max(left[3], row[3])
            else:
                bins[second] = row
    common = []
    coverage = Counter()
    longest_missing = missing_run = 0
    for second in range(lower, upper):
        value, present, fewest, most = bins.get(second, (0, 0, 0, 0))
        coverage[present] += 1
        full = present == count
        if full:
            common.append((second, value))
        missing_run = 0 if full else missing_run + 1
        longest_missing = max(longest_missing, missing_run)
        writer.writerow([window["id"], second, present, count, f"{value:.6f}" if full else "", fewest, most])
    if positive_epochs is not None:
        positive_epochs.update(second for second,value in common if value>0)
    errors = Counter()
    for info in per_gpu.values():
        errors.update(info["errors"])
    observed = sum(info["observed_seconds"] > 0 for info in per_gpu.values())
    unknown = sum(info["untimed_rows_anywhere_in_logs"] for info in per_gpu.values())
    status = "no_full_fleet_second" if not common else "complete_aligned_observations"
    if errors or unknown or observed != count:
        status = "degraded_log_integrity"
    result = {"status": status, "expected_endpoints": count, "endpoints_with_steps": observed,
              "total_whole_seconds": max(0, upper - lower), "full_coverage_seconds": len(common),
              "longest_run_without_full_coverage_s": longest_missing, "coverage_histogram": dict(sorted(coverage.items())),
              "index_errors": dict(errors), "unknown_timestamp_rows_in_job_logs": unknown, "per_endpoint": per_gpu}
    if common:
        target = window.get("metadata", {}).get("sizing", {}).get("hosted_agents")
        if target:
            result["seconds_over_fraction_of_planned_agents"] = {
                str(q): sum(value >= target * q for _,value in common) for q in (.25, .50, .75)}
        result["seconds_at_or_above_100000_generation_requests"] = sum(value >= 100000 for _,value in common)
        longest=0
        run_start=previous=None
        best_start=None
        for epoch,value in common:
            if value<100000:
                run_start=previous=None
                continue
            if previous!=epoch-1:
                run_start=epoch
            previous=epoch
            length=epoch-run_start+1
            if length>longest:
                longest,best_start=length,run_start
        result["longest_contiguous_seconds_at_or_above_100000"] = {"seconds":longest,"start_epoch":best_start}
        periods = (window.get("metadata", {}).get("client_observations") or {}).get("intervals") or []
        all_live = {second for left,right in periods for second in range(max(lower, math.ceil(left)), min(upper, math.floor(right)))}
        matched = [(t,v) for t,v in common if t in all_live]
        if all_live:
            result["during_full_client_population"] = {"whole_seconds_between_matching_client_samples": len(all_live),
                "native_full_coverage_seconds": len(matched), "mean": statistics.fmean(v for _,v in matched) if matched else None,
                "peak": max((v for _,v in matched), default=None), "best_60s": best_sustained(matched,60)}
        peak_second, value = max(common, key=lambda item: item[1])
        values = sorted(v for _, v in common)
        result.update(peak={"epoch": peak_second, "generation_requests_per_step": value,
                            "min_max_steps_per_gpu": bins[peak_second][2:4]},
                      aligned_mean=statistics.fmean(values), p10=quantile(values, .1),
                      p50=quantile(values, .5), p90=quantile(values, .9),
                      best_contiguous_mean={str(k): best_sustained(common, k) for k in (10, 30, 60)})
    best_minute=(result.get("best_contiguous_mean") or {}).get("60")
    if best_minute:
        first=best_minute["start_epoch"]
        samples=[bins[t][0] for t in range(first,first+60)]
        best_minute["seconds_at_or_above_100000"]=sum(v>=100000 for v in samples)
        best_minute["minimum"]=min(samples)
        best_minute["maximum"]=max(samples)
    if native_only:
        return result
    boundary = metrics_report(window.get("start_snapshot"), window.get("end_snapshot"), window["endpoints"], window)
    boundary["scope"] = "phase boundary snapshots"
    item = {"id": window["id"], "start": window["start"], "end": window["end"],
            "metadata": window.get("metadata", {}), "native_decode": result, "queue_and_rates": boundary}
    if boundary["status"] != "complete" and (job / "observers").is_dir():
        item["interior_queue_and_rates"] = interior_snapshots(job, window, hosts)
    return item


def parse_tracking(tracking):
    detail = {"status":"unavailable"}
    offset = re.search(r"System time\s*:\s*([0-9.eE+-]+) seconds (fast|slow)", tracking)
    synced = re.search(r"Leap status\s*:\s*(.+)", tracking)
    if offset and synced:
        detail.update(status=synced[1].strip(), local_minus_ntp_s=float(offset[1]) * (1 if offset[2] == "fast" else -1))
    delay = re.search(r"Root delay\s*:\s*([0-9.eE+-]+)", tracking)
    dispersion = re.search(r"Root dispersion\s*:\s*([0-9.eE+-]+)", tracking)
    if delay and dispersion:
        detail["root_distance_s"] = max(0,float(delay[1])) / 2 + max(0,float(dispersion[1]))
    return detail


def client_server_check(item):
    meta = item["metadata"]
    record = meta.get("record") or {}
    server = item["queue_and_rates"]
    if record.get("status") != "pass" or meta.get("phase_attempt_count") != 1 or meta.get("original_shard_audit"):
        return {"status":"unavailable","reason":"requires a single completed unsharded AUTONMI application attempt"}
    if server.get("status") != "complete" or not item["phase_separation"]["rank_eligible"]:
        return {"status":"unavailable","reason":"incomplete boundary counters or unverified predecessor drain"}
    if server["start_capture"][1] > item["start"] or server["end_capture"][0] < item["end"]:
        return {"status":"unavailable","reason":"boundary snapshots do not enclose every instant of the application attempt"}
    service = record.get("client_llm_service") or {}
    tokens = service.get("tokens") or {}
    reasons = service.get("finish_reasons") or {}
    if not all(type(x) is int for x in (service.get("calls"),service.get("errors"),service.get("retries"),
                                         tokens.get("prompt"),tokens.get("completion"))) or not reasons:
        return {"status":"unavailable","reason":"missing or incomplete final application model counters"}
    return {"status":"compared","client_calls":service["calls"],"client_errors":service["errors"],"client_retries":service["retries"],
            "client_finish_reasons":reasons,"server_finish_reasons":server["requests_finished_by_reason"],
            "server_minus_client_finished_responses":server["finished_requests"]-sum(reasons.values()),
            "server_minus_client_prompt_tokens":server["prompt_tokens"]-tokens["prompt"],
            "server_minus_client_generation_tokens":server["generation_tokens"]-tokens["completion"],
            "server_prompt_tokens":server["prompt_tokens"],"client_prompt_tokens":tokens["prompt"],
            "server_generation_tokens":server["generation_tokens"],"client_completion_tokens":tokens["completion"]}


def clock_evidence(job, hosts):
    clocks = {}
    for host in hosts:
        source = job / "observers" / host / "inventory.json"
        notes = []
        inventory = optional_json(source, notes)
        tracking = next((c.get("output", "") for c in inventory.get("commands", [])
                         if c.get("command") == ["chronyc", "tracking"] and c.get("rc") == 0), None)
        epoch = inventory.get("unix")
        if not tracking:
            source = job / "nodes" / host / "resources.jsonl"
            try:
                with source.open() as stream:
                    first = json.loads(stream.readline())
                tracking = first.get("clock_tracking")
                epoch = first.get("t")
            except (OSError, ValueError):
                pass
        detail = parse_tracking(tracking or "")
        detail.update(source=str(source), capture_epoch=epoch)
        periodic = job / "observers" / host / "clock.jsonl"
        if periodic.is_file():
            series = []
            bad = 0
            with periodic.open() as stream:
                for line in stream:
                    try:
                        row = json.loads(line)
                        start, end = float(row["unix"]), float(row["finished"])
                        if not all(math.isfinite(x) for x in (start,end)):
                            raise ValueError("nonfinite capture time")
                        selected = parse_tracking(row.get("output","") if row.get("rc") == 0 else "")
                        selected.update(capture_epoch=start, finished_epoch=end)
                        series.append(selected)
                    except (OSError,ValueError,KeyError,TypeError):
                        bad += 1
            detail.update(periodic_source=str(periodic), periodic=series, unreadable_clock_rows=bad)
        health_path = job / "observers" / host / "health-matrix.json"
        if health_path.is_file():
            health = optional_json(health_path, notes)
            replies = list((health.get("endpoints") or {}).values())
            detail["health_local_clock_reversals"] = sum(1 for r in replies if isinstance(r,dict) and
                isinstance(r.get("start"),(int,float)) and isinstance(r.get("end"),(int,float)) and r["end"] < r["start"])
        clocks[host] = detail
    return clocks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="directory for report.json and seconds.tsv.gz")
    parser.add_argument("--cache", type=Path, help="persistent host indexes (default OUT/index)")
    parser.add_argument("--terminal-end", type=float, help="terminal Slurm allocation epoch to bound interrupted attempts")
    parser.add_argument("--manifest", type=Path, help="JSON array of explicit measurement windows")
    parser.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)),
                        help="parallel CPU workers to stream logs by node")
    parser.add_argument("--timezone", default="America/New_York", help="local timezone used in the native logs")
    parser.add_argument("--verify-routes", action="store_true",
                        help="verify placement and sampled model routes from Dragon phase telemetry")
    parser.add_argument("--verify-solver-activity", action="store_true", help="match original solver completion epochs to native decode bins")
    parser.add_argument("--recover-merge", action="store_true",
                        help="recover a missing native merge from validated original shards under OUT/recovered")
    parser.add_argument("--require-native", action="store_true",
                        help="return 2 if a window has no synchronized second or has corrupt iteration evidence")
    args = parser.parse_args()
    if args.workers <= 0:
        parser.error("--workers must be positive")
    os.environ["TZ"] = args.timezone
    time.tzset()
    job = args.job.resolve()
    hosts = {}
    for endpoint_file in sorted(job.glob("nodes/*/fleet/endpoints")):
        host = endpoint_file.parents[1].name
        hosts[host] = endpoint_file.read_text().split()
    urls = (job / "fleet/endpoints").read_text().split()
    if not urls or len(urls) != len(set(urls)):
        parser.error("job endpoint manifest must be nonempty and unique")
    per_node_urls = [url for group in hosts.values() for url in group]
    if len(set(per_node_urls)) != len(per_node_urls) or not set(urls) <= set(per_node_urls):
        parser.error("active job endpoints lack unique physical node manifest entries")
    if args.manifest:
        windows, notes = json.loads(args.manifest.read_text()), []
    else:
        windows, notes = discover(job, per_node_urls, args.out, args.recover_merge, args.verify_routes, args.terminal_end)
        valid_windows = []
        for window in windows:
            try:
                validate([window],per_node_urls,job)
            except (ValueError,TypeError,OSError) as error:
                notes.append(f"{window['id']}: omitted invalid measurement window: {error}")
            else:
                valid_windows.append(window)
        windows = valid_windows
    validate(windows, per_node_urls, args.manifest.resolve().parent if args.manifest else job)
    anchor = min(w["start"] for w in windows)
    ident = hashlib.sha256(f"{job}|{args.timezone}|2".encode()).hexdigest()[:16]
    cache = (args.cache or args.out / "index").resolve() / ident
    cache.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=min(len(hosts), args.workers)) as pool:
        futures = [pool.submit(host_index, job, host, cache / f"{host}.sqlite", anchor) for host in hosts]
        indexed = [f.result() for f in futures]
    report = {"job": str(job), "timezone": args.timezone, "generated_at_epoch": time.time(),
              "index": sorted(indexed, key=lambda item: item["host"]), "clock_evidence": clock_evidence(job, hosts),
              "discovery_notes": notes, "windows": []}
    history = phase_sequence(job)
    with tempfile.TemporaryDirectory(dir=args.out) as work:
        staging = Path(work)
        with gzip.open(staging / "seconds.tsv.gz", "wt", newline="") as stream:
            writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
            writer.writerow(["window", "epoch", "observed_endpoints", "expected_endpoints",
                             "sum_mean_generation_requests_per_step", "min_steps_observed", "max_steps_observed"])
            for window in windows:
                positive = set() if args.verify_solver_activity else None
                item = phase_report(window, hosts, cache, writer, job, positive_epochs=positive)
                item["phase_separation"] = separation(job, window, history)
                item["client_server_check"] = client_server_check(item)
                item["clock_quality"] = clock_quality(report["clock_evidence"], window["endpoints"], window["start"], window["end"])
                meta = item["metadata"]
                shard_evidence = meta.get("original_shard_audit")
                if shard_evidence is not None:
                    attributable = (not shard_evidence.get("issues") and shard_evidence.get("valid_records",0) > 0
                                    and shard_evidence.get("valid_records") == shard_evidence.get("expected_shards"))
                else:
                    source = meta.get("record") or {}
                    attributable = source.get("status") in ("pass","interrupted") and source.get("sim") == "real" and source.get("llm") == "openai"
                source_job = (meta.get("record") or {}).get("slurm_job_id")
                if source_job and meta.get("slurm_allocation_id") and str(source_job) != str(meta["slurm_allocation_id"]):
                    attributable = False
                if (meta.get("pinning_inconsistent") or (meta.get("record") or {}).get("record_kind") == "partial"
                        or ("global_runtime" in meta and meta["global_runtime"].get("pass") is not True)):
                    attributable = False
                if (meta.get("campaign_outcomes") or {}).get("consistent") is False:
                    attributable = False
                if (meta.get("routing_evidence") or {}).get("status") == "inconsistent routing":
                    attributable = False
                item["workload_attribution_verified"] = attributable
                item["eligible_for_clean_ranking"] = (attributable and item["phase_separation"]["rank_eligible"] and
                    item["clock_quality"]["rank_eligible"] and meta.get("end_boundary","actual attempt end")=="actual attempt end" and item["native_decode"]["status"] == "complete_aligned_observations")
                if args.verify_solver_activity and meta.get("run_path"):
                    solver = solver_activity(window,item["native_decode"],positive,args.out,args.workers)
                    solver["clock_status"] = item["clock_quality"]["status"]
                    solver["clock_evidence_eligible"] = item["clock_quality"]["rank_eligible"]
                    item["solver_activity"] = solver
                report["windows"].append(item)
                native = item["native_decode"]
                print(f"{item['id']}  {native['status']}  aligned={native['full_coverage_seconds']}/"
                      f"{native['total_whole_seconds']}  peak={native.get('peak', {}).get('generation_requests_per_step')}  "
                      f"snapshots={item['queue_and_rates']['status']}", flush=True)
        (staging / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        for name in ("seconds.tsv.gz", "report.json"):
            (staging / name).replace(args.out / name)
    if args.require_native and any(w["native_decode"]["status"] != "complete_aligned_observations"
                                   for w in report["windows"]):
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
