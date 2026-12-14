# StellarAI multi-node runs

This experimental launcher runs **one workload per allocation**. Each host starts one Nemotron Lightning server per B200. After vLLM has allocated memory, the host starts CUDA MPS for the simulation workers. The controller waits for every host, takes boundary snapshots, runs the requested workload and shuts down the fleet.

Start with a preview from the checkout root. This command prints the planned fleet step and launcher without creating files, contacting servers or submitting a job.

```bash
python launch/stellar_ai/suite.py --dry-run --nodes 2 --job /tmp/fusion-preview \
    shards --launcher dragon --campaigns 64 --populations 1 --workers 8
```

## Choose a layout

| Layout | Where campaigns run | Campaign count argument |
| --- | --- | --- |
| [shards](shards/) | One local AUTONMI application per GPU. Slurm or Dragon starts the host supervisors. | `--campaigns` per GPU |
| [pernode](pernode/) | One independent Dragon runtime per host, with node-local calls and a contiguous slice of campaign IDs. | `--campaigns` total over the hosts |
| [global](global_runtime/) | One Dragon runtime over the whole allocation. Profiles select host-local or global model routing. | `--profile` sets campaigns per GPU |
| [refill](refill/) | A serving-only benchmark drives generated prompts against the fleet. | `--levels` counts outstanding requests per server |

With the default two monitors, one campaign hosts five agents. A hosted agent, an outstanding HTTP request and a request executing a decode step are different quantities. All physics outputs remain synthetic.

## Prepare the environment

Use a shared checkout and Python 3.12. Install the [miniapp and AUTONMI environment](../../requirements-autonmi.txt) in the campaign environment, including CUDA-enabled PyTorch. Dragon layouts also need a site-compatible Dragon build. The application-level Dragon paths need RHAPSODY and RaDEX support. See the [main guide](../../README.md#the-stellarai-run-path) and [merge notes](../../STELLAR_AI.md) for the package versions.

The serving environment is separate. The [model settings](../stellar_ai_model.env) target vLLM 0.27.1 and locally staged NVIDIA Nemotron 3.5 Lightning NVFP4 weights. Compute nodes need `nvidia-smi`, `nvidia-cuda-mps-control`, `taskset`, an allocation-private local `/tmp` shared across job steps on each host, and direct access between allocated hosts on ports 8100 through 8107. Use a trusted cluster network. The servers listen on all interfaces and the generated key travels over HTTP. Set the following variables to your own paths.

```bash
export FUSION_ENV=/path/to/campaign-env
export FUSION_SCRATCH=/path/to/shared/scratch
export FUSION_VLLM_ENV="$FUSION_SCRATCH/envs/vllm"
export FUSION_MODEL_PATH="$FUSION_SCRATCH/models/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4"
```

For Dragon, compare the active environment with the historical transport via
`python launch/stellar_ai/runtime_info.py --check-transport`. The suite records controller package versions
in `controller-runtime.json`. If you select a different worker environment, check that environment separately.

From the checkout root, set `SLURM_ACCOUNT` to your account. A first small run uses one eight-GPU node.

```bash
sbatch -A "$SLURM_ACCOUNT" launch/stellar_ai/fleet.sbatch \
    shards --launcher slurm --campaigns 8 --populations 1 --workers 2
```

For a distributed run, choose a supported interface with `--network-prefix` and override the Slurm node count. Allow time for model startup, campaign completion and shutdown.

```bash
sbatch -A "$SLURM_ACCOUNT" -N 2 --time=01:00:00 launch/stellar_ai/fleet.sbatch \
    global --profile c4-main8 --network-prefix '^bond0$' --timeout 1800
```

Pass suite options before the layout and workload options after it. Each layout has its own guide. The suite refuses an existing job directory. The individual launchers also work against an already prepared fleet in the same allocation. Keep the campaign environment and checkout consistent on every node.

## Inspect a run

The batch log prints `JOB`, the new shared directory. Set it to that path for analysis.

- `fleet/endpoints` and `nodes/<host>/hardware.json` preserve host and GPU order. The controller removes `fleet/api-key` on normal shutdown. Treat the whole directory as private, particularly after forced termination.
- `nodes/<host>/fleet/vllm-*.log`, `resources.jsonl` under each node and `observers/` contain native iterations, service counters and clock observations. These logs can be large.
- `phases/<layout>/attempt1/` contains the application outputs. For a complete campaign run look for `out/run_record.json` and review launch and merge status. Check the original shard records for interrupted runs. A partial checkpoint cannot qualify a merge.
- The [offline reducer](evidence/) writes indexes and reports to a separate directory. Missing logs, restarts, clock uncertainty and partial campaign records affect which claims can be supported.

```bash
python launch/stellar_ai/evidence/report.py "$JOB" --out "$JOB-analysis" --workers 4
```

For optional [per-forward CUDA event bounds](decode/), put `--decode-events` before the layout at submission. This enables a version-specific import hook only in vLLM processes and a clock probe on UDP port 18476. It adds overhead. Reduce the traces after shutdown with `python launch/stellar_ai/decode/reduce.py "$JOB/decode" "$JOB"`.

## Offline checks

Run `python -m pytest -q launch/stellar_ai` from the checkout with the campaign dependencies installed. The suite tests use fake services and synthetic artifacts. Live validation still requires an allocation with model weights and the site runtime.
