"""Targeted regression checks for incomplete coverage, restarts, snapshots and full-machine indexing."""
from datetime import datetime, timezone
import os
import time
import gzip
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from metrics import THRESHOLDS, interior_snapshots, metrics_report
from native import host_index, host_phase

START = 1796658960
ROOT = Path(__file__).resolve().parent


def logline(idx, sec, value):
    stamp = datetime.fromtimestamp(sec).strftime("%m-%d %H:%M:%S")
    return (f"INFO {stamp} [loggers.py:47] Engine 0: Iteration({idx}): 0 context requests, 0 context tokens, "
            f"{value} generation requests, {value} generation tokens, iteration elapsed time: 0.4\n")


def get_metrics(n, process=123):
    lines = [f"process_start_time_seconds {process}"]
    for name in ("generation_tokens_total", "prompt_tokens_total", "num_preemptions_total",
                 "request_queue_time_seconds_count"):
        lines.append(f'vllm:{name}{{engine="0"}} {n}')
    for reason in ("stop", "length", "error"):
        lines.append(f'vllm:request_success_total{{engine="0",finished_reason="{reason}"}} {n if reason=="stop" else 0}')
    for i in (*THRESHOLDS, "+Inf"):
        lines.append(f'vllm:request_queue_time_seconds_bucket{{engine="0",le="{i}"}} {n}')
    return "\n".join(lines)


def snapshot(path, sec, obj):
    with gzip.open(path, "wt") as out:
        json.dump({"t": sec, "t_end": sec + 0.2, "metrics": obj}, out)


def check_snapshots(root):
    w = {"id": "test", "start": START, "end": START + 65}
    p0, p1 = root / "before.json.gz", root / "after.json.gz"
    snapshot(p0, START, {"x": get_metrics(0), "y": get_metrics(0)})
    snapshot(p1, START + 65, {"x": get_metrics(14), "y": get_metrics(10)})
    r = metrics_report(p0, p1, ["x", "y"], w)
    assert r["status"] == "complete" and r["queue_observations"] == 24
    for bad in ({"x": get_metrics(14, process=777), "y": get_metrics(10)},
                {"x": "ERROR connection refused", "y": get_metrics(10)},
                {"x": get_metrics(10)}):
        snapshot(p1, START + 65, bad)
        assert metrics_report(p0, p1, ["x", "y"], w)["status"] == "incomplete"
    w["endpoints"] = ["x", "y"]
    for i, url in enumerate(w["endpoints"]):
        folder = root / "observers" / str(i) / "metrics"
        folder.mkdir(parents=True)
        for epoch, value in ((START, 0), (START + 2 + i, 3), (START + 62 + i, 11), (START + 66, 77)):
            snapshot(folder / f"{epoch}.json.gz", epoch + 0.4, {url: get_metrics(value)})
    interior = interior_snapshots(root, w, {"0": ["x"], "1": ["y"]})
    assert interior["status"] == "complete", interior
    assert interior["queue_observations"] == 22 and interior["valid_endpoints"] == 2


def check_index(root):
    urls = []
    for h in range(20):
        folder = root / "nodes" / f"host{h}" / "fleet"
        folder.mkdir(parents=True)
        group = [f"http://host{h}:{8100+i}" for i in range(8)]
        urls.extend(group)
        (folder / "endpoints").write_text("\n".join(group))
        for i, url in enumerate(group):
            lines = [logline(s, START + s, h * 8 + i + 1) for s in range(65)]
            if i == 7 and h == 19:
                lines[30] = ""   # 159/160 coverage and an interior index gap.
            (folder / f"vllm-{i}.log").write_text("".join(lines))
    (root / "fleet").mkdir()
    (root / "fleet/endpoints").write_text("\n".join(urls))
    m = root / "custom.json"
    m.write_text(json.dumps([{"id": "whole", "start": START, "end": START + 65, "metadata": {"runtime": "fixture"}},
                             {"id": "subset", "start": START, "end": START + 65, "endpoints": urls[:8]}]))
    out = root / "analysis"
    call = [sys.executable, str(ROOT / "report.py"), str(root), "--out", str(out),
            "--manifest", str(m), "--workers", "4", "--require-native"]
    assert subprocess.run(call).returncode == 2
    whole, subset = json.loads((out / "report.json").read_text())["windows"]
    a = whole["native_decode"]
    assert a["status"] == "degraded_log_integrity" and a["index_errors"] == {"missing_indices": 1}, a
    assert a["peak"]["generation_requests_per_step"] == sum(range(1, 161))
    assert a["full_coverage_seconds"] == 64 and a["longest_run_without_full_coverage_s"] == 1
    assert a["best_contiguous_mean"]["60"] is None
    assert subset["native_decode"]["peak"]["generation_requests_per_step"] == 36
    assert subset["native_decode"]["best_contiguous_mean"]["60"]["mean"] == 36

    # A new complete line, partial trailing line, appended newline and restart with index 0.
    folder = root / "nodes/host0/fleet"
    db = next((out / "index").glob("*/host0.sqlite"))
    tail = folder / "vllm-0.log"
    with tail.open("a") as stream:
        stream.write(logline(65, START + 65, 7))
        stream.write(logline(66, START + 66, 9).rstrip("\n"))
    host_index(root, "host0", db, START)
    b, _ = host_phase(db, [urls[0]], START + 65, START + 68)
    assert sorted(b) == [START + 65]
    with tail.open("a") as stream:
        stream.write("\n")
    (folder / "vllm-0-restart-1.log").write_text(logline(0, START + 66, 11))
    host_index(root, "host0", db, START)
    b, q = host_phase(db, [urls[0]], START + 65, START + 68)
    assert b[START + 66] == [10.0, 1, 2, 2] and q[urls[0]]["segments_with_steps"] == 2
    assert host_index(root, "host0", db, START)["bytes_indexed"] == 0
    tail.write_text(logline(0, START + 1, 17))
    host_index(root, "host0", db, START)
    b, _ = host_phase(db, [urls[0]], START, START + 70)
    assert sorted(b) == [START + 1, START + 66] and b[START + 1][0] == 17


if __name__ == "__main__":
    os.environ["TZ"] = "America/New_York"
    time.tzset()
    with TemporaryDirectory() as d:
        check_snapshots(Path(d))
        check_index(Path(d))
    print("Passed 160-endpoint coverage, sustained intervals, tail/restart/rebuild and counter integrity tests.")
