"""Run a closed-loop refill sweep against an already serving, idle vLLM fleet."""
from __future__ import annotations

import argparse
import asyncio
from collections import deque
from itertools import cycle
import json
import math
import os
from pathlib import Path
import re
import signal
from statistics import mean
import time
from urllib.parse import urlsplit

import aiohttp

# (name, calls per endpoint, ramp in seconds, estimated minimum budget).
# The budget is an admission estimate. A slow fleet can still exceed it.
TIERS = (
    ("full", (16, 64, 256, 512, 1024, 2048, 3072, 3584), 30, 3500),
    ("short", (64, 512, 2048, 3584), 60, 2200),
    ("minimal", (512, 3584), 120, 1500),
    ("knee", (512,), 60, 330),
)


def choose_tier(profile, available, warm_s=30, measure_s=90):
    for name, levels, ramp, required in TIERS:
        ramp = ramp if profile == "adaptive" else 30
        floor = len(levels) * (ramp + warm_s + measure_s)
        if profile in ("adaptive", name) and available >= max(required, floor):
            return name, levels, ramp
    raise ValueError("insufficient time after readiness checks for the selected profile")


def custom_levels(text):
    try:
        levels = tuple(int(n) for n in text.split(","))
    except ValueError:
        levels = ()
    if not levels or levels[0] < 1 or levels != tuple(sorted(set(levels))):
        raise argparse.ArgumentTypeError("levels must be strictly increasing positive integers")
    return levels


def read_urls(path):
    urls = [line.strip().rstrip("/") for line in path.read_text().splitlines() if line.strip()]
    for url in urls:
        parts = urlsplit(url)
        if (parts.scheme not in ("http", "https") or not parts.hostname or not parts.port
                or parts.username is not None or parts.path or parts.query or parts.fragment):
            raise ValueError("expected an HTTP(S) origin with a port and no credentials")
    origins = {(parts.hostname, parts.port) for parts in map(urlsplit, urls)}
    if not urls or len(origins) != len(urls):
        raise ValueError("empty or duplicate endpoint list")
    return urls


def endpoints(job, host=None):
    """Check each active endpoint belongs to one node. Ignore inactive nodes."""
    active = read_urls(job / "fleet/endpoints")
    owners = {}
    for path in sorted((job / "nodes").glob("*/fleet/endpoints")):
        for url in read_urls(path):
            if url in active:
                if url in owners:
                    raise ValueError("endpoint appears under multiple nodes")
                owners[url] = path.parents[1].name
    if set(active) != owners.keys():
        raise ValueError("active endpoint missing from node inventory")
    selected = [url for url in active if host is None or owners[url] == host]
    if not selected:
        raise ValueError("no active endpoints for requested node")
    return selected


async def prompts(model, count=32):
    """Rebuild first-generation refill requests without saved prompts or a model call."""
    from fusion_miniapp import decide, knobs, sim, tools

    k = knobs.load(preset="hundredk")
    bodies = []

    async def capture(messages, budget, reply_tokens):
        bodies.append(dict(model=model, messages=messages, max_tokens=budget + reply_tokens,
                           thinking_token_budget=budget, chat_template_kwargs={"enable_thinking": False}))
        return "[]"

    for seed in range(count):
        agent = f"a{seed}"
        context = {name: await tools.lookup(name, agent) for name in decide.lookups(k)}
        state = decide.coordinator_state(agent, seed, k, context)
        generator, reply = await decide.generator_step(decide.generator_state(agent, seed, k),
                                                        decide.start(state, k, None), k, capture)
        state, population = decide.on_population(state, reply)
        results = [sim.evaluate_fixture(knobs=decide.sim_knobs(k, seed), agent_id=agent, seed=seed,
                                        params=params, candidate_idx=i, generation=0)
                   for i, params in enumerate(population["population"])]
        _, refill = decide.on_evaluated(state, dict(results=results, t0=0, elapsed_s=0), k, None)
        await decide.generator_step(generator, refill, k, capture)
    if not bodies:
        raise ValueError("the preset produced no refill requests")
    return bodies


METRICS = {"num_requests_running": "running", "num_requests_waiting": "waiting",
           "generation_tokens_total": "generation", "prompt_tokens_total": "prompt",
           "kv_cache_usage_perc": "kv", "num_preemptions_total": "preemptions"}


def parse_metrics(text):
    values = {}
    for name, raw in re.findall(r"^vllm:(\w+)(?:\{.*\})?[ \t]+(\S+)", text, re.M):
        if name in METRICS:
            value = float(raw)
            if not math.isfinite(value) or value < 0:
                raise ValueError("invalid vLLM sample")
            key = METRICS[name]
            values[key] = values.get(key, 0) + value
    if set(METRICS.values()) - values.keys() - {"preemptions"}:
        raise ValueError("missing required vLLM metrics")
    return values


class Client:
    def __init__(self, session, url, bodies):
        self.session, self.url, self.requests = session, url, cycle(bodies)
        self.finishes = deque()
        self.window = []
        self.errors = 0

    async def sample(self):
        async with self.session.get(self.url + "/metrics", allow_redirects=False, timeout=10) as reply:
            reply.raise_for_status()
            values = parse_metrics(await reply.text())
            return time.monotonic(), values

    async def request(self):
        async with self.session.post(self.url + "/v1/chat/completions", json=next(self.requests),
                                     allow_redirects=False) as reply:
            reply.raise_for_status()
            data = await reply.json()
            tokens = data["usage"]["completion_tokens"]
            content = data["choices"][0]["message"]["content"] if data["choices"] else None
            if not isinstance(content, str) or not content.strip() or type(tokens) is not int or tokens <= 0:
                raise ValueError("invalid completion")
            return tokens

    async def probe(self):
        _, gauges = await self.sample()
        if gauges["running"] or gauges["waiting"]:
            raise ValueError("server already has work")
        await self.request()

    async def stream(self, delay):
        await asyncio.sleep(delay)
        while True:
            start = time.monotonic()
            try:
                tokens = await self.request()
            except (aiohttp.ClientError, TimeoutError, TypeError, KeyError, ValueError):
                self.errors += 1
                await asyncio.sleep(1)
                continue
            now = time.monotonic()
            self.finishes.append(now)
            self.window.append((now, now - start, tokens))

    def latency_estimate(self, target, now, lookback):
        while self.finishes and self.finishes[0] < now - lookback:
            self.finishes.popleft()
        return lookback * target / len(self.finishes) if self.finishes else math.inf


def summarize(client, samples, start, end):
    """Use the same monotonic client window at every endpoint. Server rates use the actual scrape spans."""
    calls = [(duration, tokens) for t, duration, tokens in client.window if start <= t < end]
    latencies = sorted(latency for latency, _ in calls)
    counters = ("generation", "prompt", "preemptions")
    resets = sorted({key for (_, before), (_, after) in zip(samples, samples[1:])
                     for key in counters if key in before and key in after and after[key] < before[key]})
    span = samples[-1][0] - samples[0][0]

    def delta(name):
        if name not in resets and all(name in values for _, values in samples):
            return samples[-1][1][name] - samples[0][1][name]
        return None

    generated = delta("generation")
    return dict(qualified=bool(calls and not client.errors and not resets and generated and span > 0),
                errors=client.errors, calls=len(calls), calls_s=len(calls) / (end - start),
                client_gen_tok_s=sum(n for _, n in calls) / (end - start),
                latency_mean_s=mean(latencies) if calls else None,
                latency_p99_s=latencies[math.ceil(len(calls) * .99) - 1] if calls else None,
                samples=len(samples), server_span_s=span, counter_resets=resets,
                server_gen_tok_s=generated / span if generated is not None and span > 0 else None,
                running_mean=mean(v["running"] for _, v in samples),
                waiting_max=max(v["waiting"] for _, v in samples),
                kv_max=max(v["kv"] for _, v in samples), preemptions=delta("preemptions"))


async def sweep(clients, levels, ramp, results, *, min_warm=30, min_measure=90, sample_interval=2, checkpoint=None):
    """Increase concurrency without draining between levels, replacing each completion immediately."""
    streams = []
    target = 0
    try:
        for n in levels:
            for client in clients:
                client.errors = 0
                client.window.clear()
                for i in range(n - target):
                    streams.append(asyncio.create_task(client.stream(i * ramp / (n - target))))
            target = n
            await asyncio.sleep(ramp)
            warm = time.monotonic()
            await asyncio.sleep(min_warm)
            while True:
                now = time.monotonic()
                if any(task.done() for task in streams):
                    raise RuntimeError("a request stream exited unexpectedly")
                if any(c.errors for c in clients):
                    raise ValueError("failed completion during ramp or warm-up")
                latency = max(c.latency_estimate(n, now, min_warm) for c in clients)
                if now - warm >= latency:
                    break
                await asyncio.sleep(2)

            samples = [[] for _ in clients]
            start = time.monotonic()
            until = start + max(min_measure, latency)
            while True:
                last = time.monotonic() >= until
                values = await asyncio.gather(*(c.sample() for c in clients))
                for series, value in zip(samples, values):
                    series.append(value)
                if last:
                    break
                await asyncio.sleep(min(sample_interval, max(0, until - time.monotonic())))
            end = time.monotonic()
            if any(task.done() for task in streams):
                raise RuntimeError("a request stream exited unexpectedly")
            rows = [summarize(c, series, start, end) for c, series in zip(clients, samples)]
            qualified = all(row["qualified"] for row in rows)
            results.append(dict(requests_per_endpoint=n, warm_s=start - warm, measurement_s=end - start,
                                qualified=qualified, endpoints=rows,
                                client_gen_tok_s=sum(row["client_gen_tok_s"] for row in rows) if qualified else None))
            if checkpoint:
                checkpoint()
            if not qualified:
                raise ValueError("incomplete level or failed counter checks")
    finally:
        for task in streams:
            task.cancel()
        await asyncio.gather(*streams, return_exceptions=True)


async def benchmark(args):
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    summary = dict(profile=args.profile, model=args.model, host=args.host, budget_s=args.budget_s,
                   status="not_admitted", levels=[])

    def publish():
        pending = args.out / ".summary.tmp"
        pending.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        pending.replace(args.out / "summary.json")

    deadline = time.monotonic() + args.budget_s
    phase = "setup"
    try:
        async with asyncio.timeout(args.budget_s):
            urls = endpoints(args.job, args.host)
            summary["endpoint_count"] = len(urls)
            summary["endpoints"] = urls
            bodies = await prompts(args.model)
            key = (args.job / "fleet/api-key").read_text().strip()
            if not key:
                raise ValueError("empty fleet key")
            headers = {} if key == "EMPTY" else {"Authorization": f"Bearer {key}"}
            async with aiohttp.ClientSession(headers=headers, connector=aiohttp.TCPConnector(limit=0),
                                             timeout=aiohttp.ClientTimeout(total=args.budget_s)) as session:
                clients = [Client(session, url, bodies) for url in urls]
                phase = "readiness"
                async with asyncio.timeout(args.ready_s):
                    await asyncio.gather(*(c.probe() for c in clients))
                phase = "admission"
                available = deadline - time.monotonic()
                if args.levels:
                    name, levels, ramp = "custom", args.levels, args.ramp_s
                    if available < len(levels) * (ramp + args.warm_s + args.measure_s):
                        raise ValueError("insufficient time for custom levels")
                else:
                    name, levels, ramp = choose_tier(args.profile, available, args.warm_s, args.measure_s)
                summary.update(tier=name, requested_levels=levels, ramp_s=ramp, status="partial",
                               min_warm_s=args.warm_s, min_measure_s=args.measure_s)
                phase = "sweep"
                publish()
                await sweep(clients, levels, ramp, summary["levels"], min_warm=args.warm_s,
                            min_measure=args.measure_s, sample_interval=min(2, args.measure_s / 3), checkpoint=publish)
                summary["status"] = "complete"
    except asyncio.CancelledError:
        summary.update(status="stopped", phase=phase)
    except (aiohttp.ClientError, TimeoutError, OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        # Never persist exception text from an HTTP client, credentials, or server responses.
        summary.update(phase=phase, failure=type(exc).__name__)
    finally:
        publish()
    return 0 if summary["status"] == "complete" else 1


async def main(args):
    loop = asyncio.get_running_loop()
    loop.add_signal_handler(signal.SIGTERM, asyncio.current_task().cancel)
    return await benchmark(args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    parser.add_argument("--model", required=True, help="served model name")
    parser.add_argument("--host", help="restrict to one node inventory, useful for distributed clients")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--profile", choices=("adaptive", "full", "knee"), default="adaptive")
    selection.add_argument("--levels", type=custom_levels, help="custom concurrency ladder, e.g. 1,4,16")
    parser.add_argument("--ramp-s", type=int, help="ramp per custom level (default 30 s)")
    parser.add_argument("--warm-s", type=int, default=30, help="minimum warm-up per level")
    parser.add_argument("--measure-s", type=int, default=90, help="minimum measurement per level")
    parser.add_argument("--budget-s", type=int, required=True, help="wall-time limit including probes")
    parser.add_argument("--ready-s", type=int, default=600, help="completion probe timeout")
    args = parser.parse_args()
    if args.levels:
        args.profile = "custom"
    elif args.ramp_s is not None:
        parser.error("--ramp-s requires --levels")
    if args.ramp_s is None:
        args.ramp_s = 30
    if min(args.budget_s, args.ready_s, args.warm_s, args.measure_s, args.ramp_s) <= 0:
        parser.error("expected positive time limits")
    os.umask(0o077)
    raise SystemExit(asyncio.run(main(args)))
