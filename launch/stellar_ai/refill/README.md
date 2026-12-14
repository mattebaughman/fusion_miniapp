# Optional vLLM refill benchmark

This serving-only baseline measures how fast an idle fleet answers generator refill
requests. It rebuilds a pool of 32 synthetic prompts from the miniapp's `hundredk`
preset and fixture evaluations. During timing, each completed call is replaced
immediately. Concurrency here counts **outstanding HTTP requests per endpoint**.
It says nothing about the number of active agents or simultaneous decode steps.
No campaign runs and the benchmark never submits jobs or starts servers.

Install the miniapp and `aiohttp` in the client environment. Use a trusted fleet
directory containing `fleet/endpoints`, `fleet/api-key` and
`nodes/<host>/fleet/endpoints`. Each active HTTP(S) origin must appear once in
the global list and under exactly one node. Use one origin per line without a
path. The client reads the key from the file and accepts `EMPTY` for a keyless
server. The model must accept the vLLM thinking budget and chat template fields.

From the repository root, set `JOB` to the fleet directory and `MODEL` to the
served name. Start with a small load on dedicated servers.

```bash
python launch/stellar_ai/refill/refill.py "$JOB" --model "$MODEL" \
    --out "$JOB/refill-small" --budget-s 600 --levels 1,4 --ramp-s 5
```

For the original load ladder, omit `--levels` and `--ramp-s`. The default
`--profile adaptive` selects the first tier that fits after the idle and
completion probes. The fixed `--profile knee` and `--profile full` use 30 s ramps.

| Adaptive tier | Minimum remaining seconds | Requests per endpoint | Ramp seconds |
| --- | ---: | --- | ---: |
| full | 3500 | 16, 64, 256, 512, 1024, 2048, 3072, 3584 | 30 |
| short | 2200 | 64, 512, 2048, 3584 | 60 |
| minimal | 1500 | 512, 3584 | 120 |
| knee | 330 | 512 | 60 |

The budget includes setup and probes. Leave time for teardown outside it.
Each level warms up for at least `--warm-s` (30) and measures for at least
`--measure-s` (90). Both windows extend for slow responses using the largest
estimated latency across endpoints. The estimate divides target concurrency by
recent completions per second. Slow servers can exhaust the budget.

One process drives the selected endpoints. Ensure sufficient file descriptors,
client CPU and network capacity. Use `--host HOST` with separate output directories
to distribute clients over disjoint node inventories. Independent runs have
different observation windows and cannot establish a simultaneous fleet total.

The new output directory receives `summary.json` after admission, after each
level and on exit. Rows follow the listed endpoint order. The shared-window client
rate counts tokens in calls completed in that window. Individual server rates
use sampled counters. A failed probe, request error, counter reset, absent
required metric, timeout or incomplete endpoint coverage prevents a complete
profile. Missing preemption telemetry appears as `null`. Only a complete profile
exits zero. Keep the summary private if the endpoint addresses are sensitive.

Run the offline checks with `python -m pytest -q launch/stellar_ai/refill`.
