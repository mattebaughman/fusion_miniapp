# One Dragon runtime across a StellarAI fleet

This path runs one AUTONMI application head across a prepared Slurm allocation. Every host contributes eight B200 GPUs, one vLLM endpoint per GPU and eight populations with eight CUDA simulation workers each. A campaign hosts five roles and requests 32 real inner-loop evaluations. The science model remains synthetic.

## Usage

Use the same shared checkout and Python environment on each host. The live path needs the AUTONMI layer, Dragon, RHAPSODY's native backend, RaDEX, CUDA PyTorch and the running model fleet. Set `JOB` to the directory prepared by the [StellarAI launcher](../) and use a new shared output directory per run.

```bash
driver=launch/stellar_ai/global_runtime/single_runtime.py
python "$driver" plan "$JOB" --profile c4-main8
python "$driver" run "$JOB" "$JOB/c4" --profile c4-main8 --timeout 1800
python "$driver" replay "$JOB/c4"
```

`plan` and `replay` require only Python 3.11+ and local files. Run the middle command on an allocated node while the serving step is active. It starts Dragon, checks capacity, monitors completion and writes a verdict to `evidence.json`. It leaves fleet startup and shutdown to the caller. The default Dragon network selector is `^bond0$`. Set `--network-prefix` for another interface. The timeout covers native completion. Allow extra time for model checks, teardown, placement receipts and offline reduction.

| Profile | Campaigns per GPU | Routing | Campaigns on 20 hosts |
| --- | ---: | --- | ---: |
| `c1-global8` | 8 | global | 1,280 |
| `c2-global64` | 64 | global | 10,240 |
| `c3-global780` | 780 | global | 124,800 |
| `c4-main8` | 8 | global | 1,280 |
| `c5-global180` | 180 | global | 28,800 |
| `c6-local180` | 180 | host-local | 28,800 |

C1 and C4 share a workload. Historically C1 ran with AUTONMI 0.1.1 at `56da705` and Flowgentic 0.7.1, C4 with AUTONMI 0.1.1 at `75f11bb` and Flowgentic 0.7.2. The launcher uses the active interpreter for each profile. Compare the recorded versions and commits before attributing a difference to a release. The live environment must support contiguous population placement and Flowgentic CRC32 agent affinity.

C3 requires `--short-context` for `run`. This allows more pinned roles than the advertised full-length KV capacity. The sequence cap and application context stay unchanged. Partial work never counts as a pass.

## Inputs and checks

- `JOB/fleet/endpoints` lists each host's HTTP URLs in contiguous port order from 8100 to 8107. Each `nodes/<host>/` supplies `hardware.json`, `fleet/endpoints`, server logs, a `ready` marker and live `resources.jsonl`. The launcher expects GPU ordinals 0 through 7 on every host. Keep `JOB/fleet/api-key` private. Only the endpoint list is staged next to the application's endpoint input.
- `JOB/node-tmp.txt` or `--node-tmp` names the same **node-local** path on each host with the fleet's `mps/pipe` and `mps/log` directories. A shared counter can assign the same GPU repeatedly on one host. The run's counter link resolves on each host's own filesystem so workers take consecutive ordinals there. An overlapping Slurm step verifies 64 registrations per host. Registration counts alone cannot prove per-GPU utilization.
- Global routing exposes the complete fleet. Local routing exposes eight loopback endpoints per host and checks an upper bound over possible host assignments. `routes.py` reconstructs pins from actual population hosts and checks sampled OpenTelemetry spans. A multi-host global run needs a sampled cross-node response. Local routing rejects remote or unidentified calls. Sampling cannot prove every request's route.
- Replay checks one Dragon membership, native success, unique campaigns and roles, CUDA and touch counts, host registrations, capacity, and positive request and generated-token deltas from the same physical model processes. The launcher allows up to 30 seconds for teardown after the application writes both its record and a successful exit receipt. A forced cleanup is recorded separately. Use `replay` to recheck a retained output directory, including raw traces, without altering its original verdict.

Run the portable tests with `python -m unittest discover -s launch/stellar_ai/global_runtime`.
