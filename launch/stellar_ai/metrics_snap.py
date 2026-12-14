#!/usr/bin/env python3
"""Full Prometheus /metrics text of every vLLM endpoint, kept whole (all histograms: TTFT, e2e, inter-token, queue,
prompt/generation token sizes ...). harness/sample.py keeps only selected series; differencing two of these files
gives latency and size distributions for any interval. Read-only; one gzip JSON {"t", "metrics": {url: text}} per cycle.

Usage: metrics_snap.py <endpoints_file> <api_key_file> <out_dir> [interval_s [deadline_epoch]]
  interval_s 0 (default): one snapshot and exit.  A running loop ends at the deadline or when <out_dir>/stop exists.
  METRICS_SNAP_TAG names a one-shot file (e.g. phase-start).
"""
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import os
import sys
import time
from urllib.request import ProxyHandler, Request, build_opener

endpoints, key_file, out_dir = sys.argv[1:4]
interval = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
deadline = float(sys.argv[5]) if len(sys.argv) > 5 else float("inf")
os.makedirs(out_dir, exist_ok=True)
opener = build_opener(ProxyHandler({}))


def get(url, key):
    try:
        req = Request(url.rstrip("/") + "/metrics", headers={"Authorization": "Bearer " + key})
        with opener.open(req, timeout=5) as r:
            return r.read().decode("utf-8", "replace")
    except Exception as e:   # recorded, never fatal
        return "ERROR " + repr(e)


def snap(tag=None):
    urls = open(endpoints).read().split()
    key = open(key_file).read().strip()
    t0 = time.time()
    with ThreadPoolExecutor(16) as pool:
        texts = list(pool.map(lambda u: get(u, key), urls))
    name = (tag + "-" if tag else "") + "%.0f.json.gz" % t0
    tmp = os.path.join(out_dir, name + ".tmp")
    with gzip.open(tmp, "wt") as f:
        json.dump(dict(t=t0, t_end=time.time(), metrics=dict(zip(urls, texts))), f)
    os.replace(tmp, os.path.join(out_dir, name))
    return sum(t.startswith("ERROR") for t in texts), len(urls)


if interval <= 0:
    bad, n = snap(os.environ.get("METRICS_SNAP_TAG"))
    print("metrics snapshot: %d endpoints, %d errors" % (n, bad))
    sys.exit(0)
while time.time() < deadline and not os.path.exists(os.path.join(out_dir, "stop")):
    start = time.time()
    try:
        snap()
    except Exception as e:
        print(time.time(), "snapshot failed:", repr(e), flush=True)
    time.sleep(max(1.0, interval - (time.time() - start)))
