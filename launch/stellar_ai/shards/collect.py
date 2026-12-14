"""Summarize planned shards and their fleet-wide progress, including interrupted or missing records."""

import argparse
import json
from pathlib import Path


def load(path):
    try:
        value = json.loads(path.read_text())
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def rows(path):
    if path.is_file():
        with path.open() as stream:
            for line in stream:
                try:
                    yield json.loads(line)
                except ValueError:
                    continue  # The writer may be halfway through the final line.


def progress(run, plan, stop):
    target = plan["hosted_agents"]
    samples = [row for row in rows(run / "progress.jsonl")
               if not row["after_stop"] and (stop is None or row["t"] < stop)]
    fresh = [row for row in samples if row["shards_fresh"] == plan["shards"]]
    fleet = [row for row in samples if row.get("fleet", {}).get("servers_read") == plan["shards"]
             and "generation_tokens_since_start" in row["fleet"]]
    result = {"samples": len(samples), "full_fleet_scrapes": len(fleet), "all_shards_fresh": len(fresh),
              "peak_live_agents": max((r["agents_live"] for r in fresh if r["agents_live"] is not None), default=None),
              "requests_open_peak": max((r["model_requests_open"] for r in fresh
                                         if r["model_requests_open"] is not None), default=None),
              "running_peak": max((r["fleet"]["running"] for r in fleet), default=None),
              "waiting_peak": max((r["fleet"]["waiting"] for r in fleet), default=None)}
    full = [row for row in fleet if row["shards_fresh"] == plan["shards"] and row["agents_live"] == target]
    for name, window in (("fleet_window", fleet), ("all_live_window", full)):
        result[name] = None
        if len(window) < 2:
            continue
        first, last = window[0], window[-1]
        elapsed = last["t"] - first["t"]
        counters = ("requests_finished", "generation_tokens", "prompt_tokens", "preemptions")
        delta = {k: last["fleet"][k + "_since_start"] - first["fleet"][k + "_since_start"] for k in counters}
        if elapsed > 0 and min(delta.values()) >= 0:
            result[name] = dict(delta, start_epoch_s=first["t"], end_epoch_s=last["t"], seconds=elapsed,
                                scrapes=len(window), model_calls_per_s=delta["requests_finished"] / elapsed,
                                generated_tokens_per_s=delta["generation_tokens"] / elapsed)
    return result


def collect(run):
    plan = json.loads((run / "dev-plan.json").read_text())
    shards, starts, stops, ends = [], [], [], []
    for item in plan["assignments"]:
        directory = run / "out" / item["host"] / f"shard-{item['index']}"
        status = load(directory / "status.json")
        record = load(directory / "run/run_record.json")
        counts = record.get("counts") or {}
        service = record.get("llm_service") or {}
        for times, field in ((starts, "start_epoch_s"), (stops, "stop_epoch_s"), (ends, "end_epoch_s")):
            if status.get(field) is not None:
                times.append(status[field])
        agents = (record.get("knobs") or {}).get("agents") or {}
        ok = (all(status.get(k) == v for k, v in item.items())
              and agents.get("first", 0) == item["first_campaign"] and agents.get("count") == item["campaign_count"]
              and record.get("status") == "pass" and status.get("exit_code") == 0
              and counts.get("agents") == counts.get("agents_requested") == item["campaign_count"]
              and counts.get("agents_failed") == 0 and (record.get("autonmi") or {}).get("ok") is True)
        shards.append(dict(host=item["host"], index=item["index"], first_campaign=item["first_campaign"],
                           dir=str(directory.relative_to(run)), complete=ok, exit_code=status.get("exit_code"),
                           stop_reason=status.get("stop_reason"), record_status=record.get("status"),
                           campaigns_completed=counts.get("agents"), campaigns_failed=counts.get("agents_failed"),
                           evaluations=counts.get("sims"), model_calls=service.get("calls"),
                           model_errors=service.get("errors"), generated_tokens=(service.get("tokens") or {}).get("completion")))
    totals = {}
    for key in ("campaigns_completed", "campaigns_failed", "evaluations", "model_calls", "model_errors", "generated_tokens"):
        values = [r[key] for r in shards if r[key] is not None]
        totals[key] = sum(values) if values else None
    start, stop = min(starts, default=None), min(stops, default=None)
    end = max(ends) if ends and len(ends) == plan["shards"] else None
    expected_dirs = {run / row["dir"] for row in shards}
    actual_dirs = set((run / "out").glob("*/shard-*"))
    complete = (bool(shards) and len(shards) == plan["shards"] == len(expected_dirs)
                and actual_dirs == expected_dirs and all(row["complete"] for row in shards))
    return dict(launcher=plan["launcher"], complete=complete, shards_expected=plan["shards"],
                shards_found=len(actual_dirs),
                records=sum(bool(row["record_status"]) for row in shards), campaigns_requested=plan["campaigns"],
                totals_over_available_records=totals, progress=progress(run, plan, stop),
                first_start_epoch_s=start, stop_epoch_s=stop, last_exit_epoch_s=end, shards=shards)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    report = collect(parser.parse_args().run)
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["complete"] else 1)
