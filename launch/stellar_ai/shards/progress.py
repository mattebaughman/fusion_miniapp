"""Track live agents from timestamped shard logs and vLLM counters from the physical fleet.
End when the supervisor writes progress-stop or its process disappears.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
import os
from pathlib import Path
import re
import signal
import sys
import time
from urllib.request import ProxyHandler, Request, build_opener

TICK = re.compile(r"^(\d+\.\d+) agents live=([\d-]+) model_requests_open=([\d-]+) queued=([\d-]+) "
                  r"decoding_at_servers=([\d-]+) done=([\d-]+)")
FIELDS = ("agents_live", "model_requests_open", "queued", "decoding_at_servers", "done")
COUNTERS = {"vllm:generation_tokens_total": "generation_tokens", "vllm:prompt_tokens_total": "prompt_tokens",
            "vllm:request_success_total": "requests_finished", "vllm:num_preemptions_total": "preemptions"}
GAUGES = {"vllm:num_requests_running": "running", "vllm:num_requests_waiting": "waiting"}


def last_tick(path: Path):
    try:
        with path.open("rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - 16384))
            lines = f.read().decode(errors="replace").splitlines()
    except OSError:
        return None
    for line in reversed(lines):
        m = TICK.match(line)
        if m:
            return float(m[1]), [int(v) if v.isdigit() else None for v in m.groups()[1:]]
    return None


def has_exited(path: Path) -> bool:
    try:
        return '"exit_code"' in path.read_text(errors="replace")
    except OSError:   # replaced or unreadable just now: not counted as exited; the recorder goes on
        return False


def scrape(urls, key):
    def one(url):
        opener = build_opener(ProxyHandler({}))
        try:
            with opener.open(Request(url + "/metrics", headers={"Authorization": "Bearer " + key}), timeout=4) as r:
                text = r.read().decode()
        except Exception:   # noqa: BLE001 - an unreachable server is counted, not fatal
            return None
        out = {}
        for line in text.splitlines():
            name = line.split("{", 1)[0].split(" ", 1)[0]
            target = COUNTERS.get(name) or GAUGES.get(name)
            if target and not line.startswith("#"):
                try:
                    out[target] = out.get(target, 0.0) + float(line.rsplit(" ", 1)[1])
                except ValueError:
                    pass
        return out if set(COUNTERS.values()) <= out.keys() else None
    with ThreadPoolExecutor(16) as pool:
        rows = list(pool.map(one, urls))
    ok = [r for r in rows if r]
    total = {name: sum(r.get(name, 0.0) for r in ok) for name in (*COUNTERS.values(), *GAUGES.values())}
    total["servers_read"] = len(ok)
    total["servers"] = len(urls)
    total["running_max_per_server"] = max((r.get("running", 0.0) for r in ok), default=None)
    total["waiting_max_per_server"] = max((r.get("waiting", 0.0) for r in ok), default=None)
    return total


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--shards", type=int, required=True)
    p.add_argument("--endpoints", type=Path)
    p.add_argument("--api-key-file", type=Path)
    p.add_argument("--interval", type=float, default=2.0)
    p.add_argument("--scrape", type=float, default=10.0)
    p.add_argument("--pid", type=int, default=0)
    p.add_argument("--max-seconds", type=float, default=0.0)
    p.add_argument("--deadline", type=float, default=0.0, help="the phase stop time (rows after it: after_stop)")
    p.add_argument("--log", type=Path, help="one fleet-wide line every --log-interval seconds")
    p.add_argument("--log-interval", type=float, default=10.0)
    a = p.parse_args()
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, signal.SIG_IGN)   # ended by the stop file, not by the launcher's group signal
    urls = a.endpoints.read_text().split() if a.endpoints else []
    key = a.api_key_file.read_text().strip() if a.api_key_file else ""
    t0, next_scrape, base, gone, next_log, fleet_seen = time.time(), 0.0, None, 0, 0.0, None
    with (a.run / "progress.jsonl").open("a", buffering=1) as out:
        while True:
            last = (a.run / "progress-stop").exists()
            now = time.time()
            ticks = [last_tick(f) for f in sorted((a.run / "out").glob("*/shard-*/campaign.log"))]
            ticks = [t for t in ticks if t]
            fresh = [t for t in ticks if now - t[0] <= 6]
            exited = sum(has_exited(f) for f in (a.run / "out").glob("*/shard-*/status.json"))
            # after the stop the heads cancel their agents, and a shard's ticker then counts those as done
            after_stop = (a.run / "stop-shards").exists() or bool(a.deadline and now >= a.deadline)
            row = {"t": round(now, 3), "elapsed_s": round(now - t0, 1), "after_stop": after_stop, "shards": a.shards,
                   "shards_ticking": len(ticks), "shards_fresh": len(fresh),
                   "shards_exited": exited}
            for i, name in enumerate(FIELDS):
                values = [t[1][i] for t in fresh if t[1][i] is not None]
                row[name] = sum(values) if values else None
            if urls and (now >= next_scrape or last):
                next_scrape = now + a.scrape
                fleet = scrape(urls, key)
                if base is None and fleet["servers_read"] == len(urls):
                    base = {k: fleet[k] for k in COUNTERS.values()}
                    row["fleet_baseline"] = base
                if base is not None and fleet["servers_read"] == len(urls):
                    for k in COUNTERS.values():
                        fleet[k + "_since_start"] = fleet[k] - base[k]
                row["fleet"] = fleet_seen = fleet
            out.write(json.dumps(row) + "\n")
            if a.log and (now >= next_log or last):
                next_log = now + a.log_interval
                f = fleet_seen or {}
                with a.log.open("a") as lg:
                    lg.write(f"{datetime.fromtimestamp(now).astimezone().isoformat(timespec='seconds')} "
                             f"elapsed_s={now - t0:.0f} after_stop={int(after_stop)} agents_live={row['agents_live']} "
                             f"model_requests_open={row['model_requests_open']} queued={row['queued']} "
                             f"decoding_at_servers={row['decoding_at_servers']} done={row['done']} "
                             f"shards_fresh={row['shards_fresh']}/{a.shards} shards_exited={exited} "
                             f"servers_running={f.get('running')} servers_waiting={f.get('waiting')} "
                             f"requests_finished={f.get('requests_finished_since_start')} "
                             f"generated_tokens={f.get('generation_tokens_since_start')}\n")
            if (ticks or last) and not after_stop:
                show = lambda v: "-" if v is None else str(v)   # noqa: E731
                extra = ""
                if "fleet" in row:
                    f = row["fleet"]
                    extra = (f" servers_running={f['running']:.0f} servers_waiting={f['waiting']:.0f} "
                             f"generated_tokens={f.get('generation_tokens_since_start', 0):.0f}")
                print(f"{datetime.fromtimestamp(now).astimezone().isoformat(timespec='milliseconds')} "
                      f"agents live={show(row['agents_live'])} model_requests_open={show(row['model_requests_open'])} "
                      f"queued={show(row['queued'])} decoding_at_servers={show(row['decoding_at_servers'])} "
                      f"done={show(row['done'])} shards={row['shards_fresh']}/{a.shards} exited={exited}{extra}",
                      flush=True)
            if last:
                return 0
            if a.pid:
                try:
                    os.kill(a.pid, 0)
                    gone = 0
                except OSError:
                    gone += 1
                    if gone > 30:   # the step's srun is gone and nobody asked for the last row
                        return 0
            if a.max_seconds and now - t0 > a.max_seconds:
                return 0
            time.sleep(a.interval)


if __name__ == "__main__":
    sys.exit(main())
