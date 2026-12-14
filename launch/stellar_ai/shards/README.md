# One AUTONMI application per GPU

Use this launcher inside an allocation with a running StellarAI model fleet. Every GPU runs one model server and one local miniapp. Each app gets a one-line endpoint file, a disjoint campaign ID range and dedicated CPUs. With `--launcher slurm`, one Slurm step starts a supervisor on each host. With `--launcher dragon`, Dragon verifies the selected hosts and releases all supervisors together. Both modes run the application with `--runtime local`. For one distributed application, see [global_runtime](../global_runtime/).

## Prepare a run

Use Python 3.11 or 3.12 with PyYAML for the launcher and a shared AUTONMI environment for `--venv`. The Dragon mode also needs Dragon in `--dragon-venv` (defaults to the app environment) and may require `--network-prefix` for your interconnect. All hosts need the same checkout and environment paths. The upstream Dragon and AUTONMI installations are separate dependencies.

Set `JOB` to the fleet directory. The launcher reads `fleet/endpoints`, `fleet/api-key`, `nodes/<host>/fleet/endpoints`, `nodes/<host>/hardware.json` and `node-tmp.txt`. To supply the absolute node-local root of `mps/pipe` and `mps/log` yourself, use `--node-tmp`. Use a new output directory per attempt. From the repository root, preview the tagged64 shape as follows.

```sh
python launch/stellar_ai/shards/run.py \
  --job "$JOB" --out "$JOB/phases/tagged64/attempt1" \
  --launcher dragon --venv "$FUSION_ENV" --dragon-venv "$DRAGON_ENV" \
  --campaigns 64 --populations 1 --workers 8 --dry-run
```

The preview validates the manifests and sequence cap, then prints the plan and commands. It skips network calls and Slurm. Remove `--dry-run` to execute. Use `--hosts host-b,host-a` to select or reorder hosts. The first campaign ID follows `agents.first` unless overridden with `--first`. All hosts need the same number of GPUs. The first two CPU cores per server belong to vLLM, and the remaining cores are divided evenly among shards.

| Profile | Launcher | Campaigns per GPU | Populations per GPU | Workers per population | Options |
| --- | --- | ---: | ---: | ---: | --- |
| tagged64 | dragon | 64 | 1 | 8 | Full-context KV check |
| Dense b3 | dragon | 812 | 4 | 2 | `--short-context` |
| Dense b1 control | slurm | 812 | 4 | 2 | `--short-context` |

These profiles specify workload geometry. The original tagged64 and b3 experiments used AUTONMI v0.1.1. The control used a different checkout and dependency stack. This launcher always uses the current checkout, so identical geometry alone does not reproduce the original comparison.

Each campaign hosts three roles plus the configured monitor slots. With two monitors, b3 pins 4,060 agents per server. The default preflight checks that every server has enough KV capacity for all its agents at maximum context length. `--short-context` allows a higher load for shorter requests while retaining the sequence limit, model identity and context-length checks. To vary the first wave, use `--knobs` with a YAML overlay setting `agents.start_together` to false plus `--stagger-batch` and `--stagger-interval`.

## Stop and inspect

Set `--seconds` to bound the application interval, including supervisor startup. Allow additional time for preflight, shutdown, and merging. To end an attempt early, create `stop-shards` in the attempt directory. Supervisors ask each application head to finish its record before terminating its process group after `--grace` seconds.

`dev-plan.json` records assignments, and `selected-fleet/` holds the endpoint order, pin counts and KV check. Dragon adds `dragon-placement.jsonl`. The launcher writes sampled client and server counters to `progress.jsonl` and a summary of available records to `dev_summary.json`. The reported peak counts use fresh shard samples. The all-live window uses the first and last complete scrapes at target concurrency and makes no claim about unsampled times. These counters describe application activity and server throughput. See [evidence](../evidence/) for native decode evidence.

An incomplete or interrupted attempt exits nonzero and retains original records in `out/<host>/shard-<index>/run/`. Only a successful launch with all shards passing invokes `fusion_miniapp.merge_records` to produce `out/run_record.json`. The launcher sets `complete` in `dev_summary.json` only after the merged record passes and includes a campaign digest (`results_sha256`). Inspect individual shard results offline with `python launch/stellar_ai/shards/collect.py "$ATTEMPT"`. That command checks shard completion only. Run the CPU tests with `python -m unittest discover -s launch/stellar_ai/shards`.
