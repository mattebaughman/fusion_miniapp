#!/usr/bin/env python3
"""Continuously sample one allocated compute node. All timestamps are Unix UTC seconds."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import fcntl
from http.client import HTTPException
import io
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import time
from threading import Event
from urllib.request import build_opener, ProxyHandler, Request


GPU_FIELDS = {
    "index": "index", "uuid": "uuid", "name": "name",
    "driver_version": "driver", "utilization.gpu": "gpu_util_pct",
    "utilization.memory": "memory_util_pct", "memory.used": "memory_used_mib",
    "memory.total": "memory_total_mib", "power.draw": "power_w", "temperature.gpu": "temp_c",
}
COUNTERS = {
    "prompt_tokens_total", "generation_tokens_total", "request_success_total", "num_preemptions_total",
    "prefix_cache_hits_total", "prefix_cache_queries_total",
}
GAUGES = {"num_requests_running", "num_requests_waiting", "kv_cache_usage_perc", "gpu_cache_usage_perc"}
LATENCIES = {"e2e_request_latency_seconds", "time_to_first_token_seconds",
             "inter_token_latency_seconds", "request_queue_time_seconds"}
WANTED = COUNTERS | GAUGES | {f"{name}_{suffix}" for name in LATENCIES for suffix in ("sum", "count")} \
    | {"request_queue_time_seconds_bucket", "num_requests_waiting_by_reason"}   # 2026-12-07: queue-time histogram
METRIC = re.compile(r'^(vllm:([a-zA-Z0-9_]+)(?:\{.*\})?)\s+(\S+)(?:\s+\S+)?$')


def parse_metrics(body):
    metrics = {}
    for line in body.splitlines():
        if line.startswith("process_start_time_seconds "):
            value = float(line.split()[1])
            if math.isfinite(value):
                metrics["process_start_time_seconds"] = value
            continue
        match = METRIC.match(line)
        if match and match[2] in WANTED:
            value = float(match[3])
            if math.isfinite(value):
                metrics[match[1]] = value
    return metrics


def read_endpoint(url, key):
    try:
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        request = Request(url.rstrip("/") + "/metrics", headers=headers)
        with build_opener(ProxyHandler({})).open(request, timeout=2) as response:
            values = parse_metrics(response.read().decode())
        if not any(k.startswith("vllm:") for k in values):
            raise ValueError("no supported vLLM metrics")
        return {"t": time.time(), "metrics": values}
    except (OSError, ValueError, HTTPException) as err:
        return {"t": time.time(), "error": type(err).__name__ + ": " + str(err)}


def gpu_sample():
    args = ["nvidia-smi", "--query-gpu=" + ",".join(GPU_FIELDS), "--format=csv,noheader,nounits"]
    proc = subprocess.run(args, capture_output=True, text=True, timeout=4, check=True)
    rows = []
    for row in csv.reader(proc.stdout.splitlines(), skipinitialspace=True):
        if len(row) != len(GPU_FIELDS):
            raise ValueError(f"unexpected nvidia-smi field count {len(row)}")
        values = {}
        for key, value in zip(GPU_FIELDS.values(), row):
            if key in {"uuid", "name", "driver"}:
                values[key] = value
            elif value in {"N/A", "[N/A]", "[Not Supported]"}:
                values[key] = None
            else:
                # Drivers on the B200 nodes return decimal temperature and power (and
                # can return decimal utilization or memory). Only the index is integral.
                values[key] = int(value) if key == "index" else float(value)
        rows.append(values)
    return rows


def proc_sample():
    stat = Path("/proc/stat").read_text().splitlines()[0].split()[1:9]
    cpu = dict(zip(("user", "nice", "system", "idle", "iowait", "irq", "softirq", "steal"), map(int, stat)))
    memory = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, value = line.split(":", 1)
        if key in ("MemTotal", "MemAvailable", "SwapFree", "SwapTotal", "Dirty"):
            memory[key] = int(value.split()[0])
    network = {}
    for line in Path("/proc/net/dev").read_text().splitlines()[2:]:
        name, fields = line.split(":", 1)
        fields = fields.split()
        if name.strip() != "lo":
            network[name.strip()] = {"rx_bytes": int(fields[0]), "tx_bytes": int(fields[8])}
    return {"cpu_ticks": cpu, "memory_kib": memory, "load_avg": list(os.getloadavg()), "network": network}


def get_text(command):
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=2, check=True)
        return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def sample(args, stop, stream):
    host = socket.gethostname().split(".")[0]
    def write(event, **row):
        print(json.dumps({"event": event, "t": time.time(), "host": host, **row},
                         separators=(",", ":"), allow_nan=False), file=stream, flush=True)

    write("start", pid=os.getpid(), resumed=args.resume, interval_s=args.interval,
          machine=os.uname().machine, kernel=os.uname().release,
          cpu_count=os.cpu_count(), cpu_affinity=sorted(os.sched_getaffinity(0)), clk_tck=os.sysconf("SC_CLK_TCK"),
          clock_tracking=get_text(["chronyc", "-n", "tracking"]),
          source="nvidia-smi" if args.gpu_only else "procfs, nvidia-smi, vLLM /metrics",
          slurm={k: os.environ[k] for k in ["SLURM_JOB_ID", "SLURM_STEP_ID", "SLURM_JOB_NODELIST",
                                            "SLURM_JOB_GPUS", "CUDA_VISIBLE_DEVICES"] if k in os.environ})
    with ThreadPoolExecutor(max_workers=16) as workers:
        while not stop.is_set() and not (args.stop_file and args.stop_file.exists()):
            start = time.monotonic()
            row = {"sample_start": time.time(), "monotonic_ns": time.monotonic_ns()}
            futures = {"gpus": workers.submit(gpu_sample)}
            if not args.gpu_only:
                futures["node"] = workers.submit(proc_sample)
            endpoints = {}
            if args.endpoints is not None:
                try:
                    urls = args.endpoints.read_text().split()
                    key = args.api_key_file.read_text().strip() if args.api_key_file else None
                    endpoints = {url: workers.submit(read_endpoint, url, key) for url in dict.fromkeys(urls)}
                    if not urls:
                        row["endpoints_error"] = "empty endpoints file"
                except OSError as err:
                    row["endpoints_error"] = str(err)
            for name, future in futures.items():
                try:
                    row[name] = future.result()
                except (OSError, ValueError, subprocess.SubprocessError) as err:
                    row[name + "_error"] = str(err)
            row["endpoints"] = {url: future.result() for url, future in endpoints.items()}
            row["duration_s"] = time.monotonic() - start
            write("sample", **row)
            if args.once:
                break
            stop.wait(max(0, args.interval - row["duration_s"]))
    write("stop")


def recover_last_line(raw, path):
    """Keep complete rows, saving any unfinished write separately before resuming."""
    end = raw.seek(0, os.SEEK_END)
    if not end:
        return
    raw.seek(-1, os.SEEK_END)
    if raw.read(1) == b"\n":
        return
    offset = end
    while offset:
        start = max(0, offset - 8192)
        raw.seek(start)
        pos = raw.read(offset - start).rfind(b"\n")
        if pos >= 0:
            offset = start + pos + 1
            break
        offset = start
    raw.seek(offset)
    tail = raw.read()
    try:
        json.loads(tail)
    except (ValueError, UnicodeDecodeError):
        fragment = path.with_name(f"{path.name}.{time.time_ns()}.partial")
        with fragment.open("xb") as saved:
            saved.write(tail)
        raw.truncate(offset)
    else:
        raw.write(b"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--resume", action="store_true", help="append after a previous sampler has exited")
    parser.add_argument("--endpoints", type=Path, help="one node-local vLLM URL per line")
    parser.add_argument("--api-key-file", type=Path)
    parser.add_argument("--interval", type=float, default=2)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--gpu-only", action="store_true", help="collect only nvidia-smi samples")
    parser.add_argument("--stop-file", type=Path, help="finish when this marker exists")
    args = parser.parse_args()
    if args.gpu_only and (args.endpoints or args.api_key_file):
        parser.error("--gpu-only cannot take endpoint or API key arguments")
    if args.interval <= 0 or not math.isfinite(args.interval):
        parser.error("--interval must be positive and finite")
    stop = Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a+b" if args.resume else "xb") as raw:
        fcntl.flock(raw, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.resume:
            recover_last_line(raw, args.out)
        with io.TextIOWrapper(raw, encoding="utf-8") as stream:
            sample(args, stop, stream)


if __name__ == "__main__":
    main()
