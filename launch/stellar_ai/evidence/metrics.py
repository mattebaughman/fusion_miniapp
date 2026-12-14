"""Difference the phase's two full Prometheus snapshots on identical per-endpoint series."""

from collections import Counter
import gzip
import json
import math
import re

THRESHOLDS = (0.3, 0.5, 1.0, 2.5, 5.0, 10.0)
COUNTERS = {"request_success_total", "generation_tokens_total", "prompt_tokens_total",
            "num_preemptions_total", "request_queue_time_seconds_count", "request_queue_time_seconds_bucket"}
PREFIX = tuple("vllm:" + metric for metric in COUNTERS)
LABEL = re.compile(r'(\w+)="((?:\\.|[^"\\])*)"')


def parse(payload):
    if payload.startswith("ERROR"):
        raise ValueError("snapshot endpoint scrape failed")
    values = {}
    started = None
    for line in payload.splitlines():
        if line.startswith("process_start_time_seconds "):
            started = float(line.split()[1])
        if not line.startswith(PREFIX):
            continue
        series, _, number = line.rpartition(" ")
        metric, _, labels_raw = series.removeprefix("vllm:").partition("{")
        if metric not in COUNTERS:
            continue
        labels = tuple(sorted(LABEL.findall(labels_raw)))
        if metric == "request_queue_time_seconds_bucket" and float(dict(labels)["le"]) not in (*THRESHOLDS, math.inf):
            continue
        key = (metric, labels)
        value = float(number)
        if value < 0 or not math.isfinite(value) or key in values:
            raise ValueError("invalid or duplicate counter")
        values[key] = value
    if started is None or not math.isfinite(started):
        raise ValueError("missing process_start_time_seconds")
    return started, values


def endpoint_delta(first, second):
    start_generation, first_values = parse(first)
    end_generation, last_values = parse(second)
    if start_generation != end_generation:
        raise ValueError("process restarted between snapshots")
    if set(first_values) != set(last_values):
        raise ValueError("counter series changed across snapshots")
    totals = Counter()
    for (metric, labels), end in last_values.items():
        value = end - first_values[metric, labels]
        if value < 0:
            raise ValueError("counter decreased across snapshots")
        labels = dict(labels)
        if metric == "request_queue_time_seconds_bucket":
            metric = f"queue_le_{float(labels['le'])}"
        if metric == "request_success_total":
            reason = labels["finished_reason"]
            totals["finished_reason_" + reason] += value
        totals[metric] += value
    required = COUNTERS - {"request_queue_time_seconds_bucket"}
    if not required <= totals.keys() or "queue_le_inf" not in totals:
        raise ValueError("counter family missing")
    count = totals["request_queue_time_seconds_count"]
    if count != totals["queue_le_inf"]:
        raise ValueError("queue count disagrees with +Inf bucket")
    last = 0
    for threshold in THRESHOLDS:
        name = f"queue_le_{threshold}"
        if name not in totals or not last <= totals[name] <= count:
            raise ValueError(f"missing or inconsistent histogram bucket {threshold}")
        last = totals[name]
    return totals


def read_snapshot(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as stream:
        obj = json.load(stream)
    start = float(obj["t"])
    end = float(obj.get("t_end", start))
    if not (math.isfinite(start) and math.isfinite(end) and end >= start):
        raise ValueError("invalid snapshot capture times")
    return start, end, obj["metrics"]


def metrics_report(start_path, end_path, endpoints, window):
    if not start_path or not end_path:
        return {"status": "unavailable", "reason": "matched start and end snapshots absent"}
    try:
        a, b, before = read_snapshot(start_path)
        c, d, after = read_snapshot(end_path)
        if c <= b or b > window["end"] or c < window["start"]:
            raise ValueError("snapshot sampling intervals do not bracket any part of the phase")
        total = Counter()
        errors = {}
        for endpoint in endpoints:
            try:
                total.update(endpoint_delta(before[endpoint], after[endpoint]))
            except (KeyError, ValueError, TypeError) as error:
                errors[endpoint] = str(error)
    except (OSError, ValueError, TypeError, KeyError) as error:
        return {"status": "unavailable", "reason": str(error)}
    result = {"status": "incomplete" if errors else "complete",
              "start_file": str(start_path), "end_file": str(end_path),
              "start_capture": [a, b], "end_capture": [c, d], "interval_seconds": c - a,
              "capture_offset_from_phase_s": [a - window["start"], c - window["end"]],
              "valid_endpoints": len(endpoints) - len(errors), "endpoint_errors": errors}
    if errors:
        return result
    count = total["request_queue_time_seconds_count"]
    result.update({"requests_finished_by_reason": {k.removeprefix("finished_reason_"): int(v)
                                                    for k, v in total.items() if k.startswith("finished_reason_")},
                   "finished_requests": int(total["request_success_total"]), "prompt_tokens": int(total["prompt_tokens_total"]),
                   "generation_tokens": int(total["generation_tokens_total"]),
                   "finished_requests_per_s": total["request_success_total"] / (c - a),
                   "generation_tokens_per_s": total["generation_tokens_total"] / (c - a),
                   "prompt_tokens_per_s": total["prompt_tokens_total"] / (c - a),
                   "preemptions": int(total["num_preemptions_total"]), "queue_observations": int(count),
                   "queue_wait_above_s": {str(x): int(count - total[f"queue_le_{x}"]) for x in THRESHOLDS}})
    return result


def interior_snapshots(job, window, hosts):
    """Sum each host's endpoint rates inside its own explicitly reported observation interval."""
    selected = set(window["endpoints"])
    reports = {}
    for host, urls in hosts.items():
        subset = selected.intersection(urls)
        if not subset:
            continue
        folder = job / "observers" / host / "metrics"
        candidates = []
        for path in folder.glob("*.json.gz"):
            epoch = path.name.split(".", 1)[0]
            if epoch.isdigit() and math.floor(window["start"]) <= int(epoch) <= math.floor(window["end"]):
                candidates.append((int(epoch), path))
        candidates.sort()
        def inside(items):
            for _, path in items:
                try:
                    start, end, _ = read_snapshot(path)
                    if start >= window["start"] and end <= window["end"]:
                        return path
                except (ValueError, OSError, KeyError):
                    continue
        first, last = inside(candidates), inside(reversed(candidates))
        if first is None or first == last:
            reports[host] = {"status": "unavailable", "reason": "fewer than two complete in-window observer captures"}
        else:
            reports[host] = metrics_report(first, last, sorted(subset), window)
    complete = {host: result for host, result in reports.items() if result["status"] == "complete"}
    if not complete:
        return {"status": "unavailable", "reason": "no node has a complete pair of in-window observer captures"}
    result = {"status": "incomplete", "scope": "per-node interior observation windows",
              "hosts": reports, "valid_hosts": len(complete), "required_hosts": len(reports)}
    if len(complete) != len(reports):
        return result
    overlap = [max(r["start_capture"][1] for r in complete.values()), min(r["end_capture"][0] for r in complete.values())]
    result["common_overlap_epoch"] = overlap
    if overlap[0] >= overlap[1]:
        result["reason"] = "per-node observation intervals lack a common overlap"
        return result
    result["status"] = "complete"
    result["start_time_spread_s"] = max(r["start_capture"][0] for r in complete.values()) - min(r["start_capture"][0] for r in complete.values())
    result["end_time_spread_s"] = max(r["end_capture"][0] for r in complete.values()) - min(r["end_capture"][0] for r in complete.values())
    for key in ("valid_endpoints", "finished_requests", "prompt_tokens", "generation_tokens", "finished_requests_per_s", "generation_tokens_per_s", "prompt_tokens_per_s",
                "preemptions", "queue_observations"):
        result[key] = sum(r[key] for r in complete.values())
    for key in ("queue_wait_above_s", "requests_finished_by_reason"):
        summed = Counter()
        for r in complete.values():
            summed.update(r[key])
        result[key] = dict(summed)
    return result
