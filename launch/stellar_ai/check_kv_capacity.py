"""Check the live model, full-context KV pool and sequence ceiling for every PR3 endpoint.

Offline replay uses the job's pinned.json, endpoint manifests and vLLM startup
logs together with saved model responses and metrics. Output is kv-capacity.json.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
import json
import math
from pathlib import Path
import re
import sys
import time
from urllib.parse import urlsplit
from urllib.request import build_opener, ProxyHandler, Request


MODEL = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4"
CONTEXT = 32768
LABEL = re.compile(r'(\w+)="((?:\\.|[^"\\])*)"')
SEQ = re.compile(rb"""['"]max_num_seqs['"]\s*:\s*(\d+)""")


def read_live(url, key):
    opener = build_opener(ProxyHandler({}))

    def get(suffix):
        request = Request(url.rstrip("/") + suffix, headers={"Authorization": f"Bearer {key}"})
        with opener.open(request, timeout=4) as response:
            return response.read().decode()

    for attempt in range(3):
        try:
            return {"models": json.loads(get("/v1/models")), "metrics": get("/metrics")}
        except (OSError, ValueError, HTTPException):
            if attempt == 2:
                raise
            time.sleep(1)


def logged_sequence_limits(job):
    limits = {}
    for manifest in job.glob("nodes/*/fleet/endpoints"):
        for index, url in enumerate(manifest.read_text().split()):
            endpoint = urlsplit(url)
            if endpoint.hostname != manifest.parents[1].name or endpoint.port != 8100 + index:
                raise ValueError(f"{manifest}: endpoint {url} disagrees with host or local GPU index {index}")
            # The last generation is the server process that most recently started.
            base = manifest.parent / f"vllm-{index}.log"
            restarts = manifest.parent.glob(f"vllm-{index}-restart-*.log")
            path = max(restarts, key=lambda p: int(p.stem.rsplit("-", 1)[1]), default=base)
            if path.is_file():
                with path.open("rb") as log:
                    for line in log:
                        if b"non-default args:" in line and (match := SEQ.search(line)):
                            limits[url] = (int(match[1]), str(path.relative_to(job)))
                            break
    return limits


def check(snapshot, pins, configured_limit, logged, short_context):
    models = snapshot["models"]["data"]
    model = next((model for model in models if isinstance(model, dict) and model.get("id") == MODEL), None)
    if model is None or model.get("max_model_len") != CONTEXT:
        raise ValueError(f"{MODEL} with max_model_len={CONTEXT} missing from /v1/models")
    cache_lines = [line for line in snapshot["metrics"].splitlines()
                   if line.startswith("vllm:cache_config_info{")]
    if len(cache_lines) != 1:
        raise ValueError(f"expected one cache_config_info series, got {len(cache_lines)}")
    info = dict(LABEL.findall(cache_lines[0]))
    concurrency = float(info["kv_cache_max_concurrency"])
    if not math.isfinite(concurrency) or concurrency < 1:
        raise ValueError("invalid advertised full-context KV concurrency")
    blocks = int(info["num_gpu_blocks"])
    if concurrency > blocks:
        raise ValueError("advertised full-context concurrency exceeds the GPU block pool")
    # vLLM reports pool size / whole blocks per max-length request across all
    # cache groups. The allocator keeps one null block out of the free list.
    blocks_per_request = round(blocks / concurrency)
    if not math.isclose(blocks / blocks_per_request, concurrency, rel_tol=1e-9):
        raise ValueError("advertised concurrency is inconsistent with whole grouped blocks per request")
    kv_limit = (blocks - 1) // blocks_per_request
    if "max_num_seqs" in info:
        sequence_limit, source = int(info["max_num_seqs"]), "cache_config_info"
        if logged and sequence_limit != logged[0]:
            raise ValueError("cache metadata and server process log disagree on max_num_seqs")
    elif logged:
        sequence_limit, source = logged
    else:
        raise ValueError("no independent server evidence for max_num_seqs")
    if sequence_limit != configured_limit or sequence_limit < 1:
        raise ValueError(f"server sequence limit {sequence_limit} disagrees with launcher {configured_limit}")
    return {
        "model": MODEL, "max_model_len": CONTEXT, "max_num_seqs": sequence_limit,
        "sequence_limit_source": source, "kv_cache_max_concurrency": concurrency,
        "num_gpu_blocks": blocks, "blocks_per_full_context": blocks_per_request,
        "reserved_null_blocks": 1, "full_context_kv_limit": kv_limit,
        "pinned_agents": pins, "sequence_limit_sufficient": pins <= sequence_limit,
        "full_context_kv_sufficient": pins <= kv_limit,
        "passed": pins <= sequence_limit and (short_context or pins <= kv_limit),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("--short-context", action="store_true",
                        help="label a short-context experiment and allow pins above full-length KV capacity")
    parser.add_argument("--fixture", type=Path,
                        help="replay model responses and Prometheus metrics keyed by endpoint "
                             "from a JSON file, using the job's vLLM startup logs for max_num_seqs")
    args = parser.parse_args()
    job = args.job
    report = {"mode": "short-context experiment" if args.short_context else "full context",
              "source": "offline fixture" if args.fixture else "live servers",
              "timestamp": time.time(), "passed": False, "servers": {}}
    try:
        urls = (job / "fleet/endpoints").read_text().split()
        pinned = json.loads((job / "pinned.json").read_text())
        pins = pinned["pinned_per_server"]
        cap = pinned["max_num_seqs"]
        if not urls or len(set(urls)) != len(urls) or set(urls) != set(pins):
            raise ValueError("fleet endpoints and pinned endpoints must be identical and unique")
        if type(cap) is not int or cap < 1 or any(type(n) is not int or n < 0 for n in pins.values()):
            raise ValueError("invalid pin counts or PR3 server sequence limit")
        limits = logged_sequence_limits(job)
        fixture = json.loads(args.fixture.read_text()) if args.fixture else None
        key = None if args.fixture else (job / "fleet/api-key").read_text().strip()

        def inspect(url):
            try:
                sample = fixture[url] if fixture is not None else read_live(url, key)
                return check(sample, pins[url], cap, limits.get(url), args.short_context)
            except (OSError, ValueError, KeyError, TypeError, HTTPException) as exc:
                return {"passed": False, "pinned_agents": pins[url], "error": str(exc)}

        with ThreadPoolExecutor(max_workers=min(16, len(urls))) as pool:
            report["servers"] = dict(zip(urls, pool.map(inspect, urls)))
        report["passed"] = all(s["passed"] for s in report["servers"].values())
    except (OSError, ValueError, KeyError, TypeError) as exc:
        report["error"] = str(exc)
    output = job / "kv-capacity.json"
    temp = output.with_suffix(".tmp")
    temp.write_text(json.dumps(report, indent=2) + "\n")
    temp.replace(output)
    print(f"KV capacity gate ({report['mode']}) {'passed' if report['passed'] else 'failed'}. Evidence in {output}")
    if not report["passed"]:
        for url, result in report["servers"].items():
            if not result["passed"]:
                print(url, result)
        if "error" in report:
            print(report["error"])
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
