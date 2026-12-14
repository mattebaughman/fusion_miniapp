# Offline StellarAI evidence

Run the reducer against the shared job directory produced by [suite.py](../suite.py). Use a separate output directory. The normal reduction reads local files using the Python standard library and does not need model credentials, Dragon or a GPU.

```sh
python launch/stellar_ai/evidence/report.py "$JOB" --out "$REPORT" \
    --workers 4 --verify-routes --verify-solver-activity
```

The reducer discovers `phases/<layout>/attempt<number>` using `started_at` and `ended_at`. It matches physical endpoints against each node's fleet inventory before aggregating vLLM iteration logs. Only participating GPUs contribute, even if the phase snapshots cover the entire allocation.

| Layout | Endpoint and pin sources inside each attempt | Application records |
| --- | --- | --- |
| Shards | `selected-fleet/fleet/endpoints` and `selected-fleet/pinned.json` | `out/<host>/shard-<index>/run/` |
| Per node | `fleet/endpoints` and `pinned.json` | `out/<host>/run/` |
| Global | `physical-endpoints` and the `pinned` object in `request.json` | `out/` |

Older phase-level inventories remain supported. For a custom run, `--manifest windows.json` accepts an array of objects with unique `id`, Unix `start` and `end` seconds, and an optional `endpoints` array. The optional `start_snapshot` and `end_snapshot` files are relative to the manifest. `--timezone` specifies the timezone used by the vLLM logs and defaults to America/New_York.

## Read the results

- `report.json` contains measurement windows, endpoint coverage, queue and token counters, clock checks, and application evidence. Check `discovery_notes` for omissions. A window can have usable server measurements even when campaigns failed or stopped early.
- `seconds.tsv.gz` shows full and partial coverage by whole second. The decode statistic sums each GPU's mean generation requests per scheduler step for that second. A sustained peak requires a contiguous interval with every selected GPU represented. `--require-native` returns exit code 2 if any window lacks aligned observations or has damaged iteration logs.
- `run_record.partial.json` is an incomplete checkpoint even if its base status says pass. A final `run_record.json` takes precedence. A checkpoint alone cannot validate the workload or participate in merge recovery.
- `--recover-merge` runs the checkout's native merger using the current Python environment for validated sets of final records. It writes only under the report directory and needs the miniapp dependencies. Original records stay in place.

Run each `test_*.py` script directly with Python. The fixtures cover all three launch layouts, interrupted records, route and solver attribution paths, service restarts, incomplete logs, and 160-endpoint indexing.
