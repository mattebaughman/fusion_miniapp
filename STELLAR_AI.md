# StellarAI merge guide

`stellar_ai` collects the reusable miniapp changes from the StellarAI experiments through December 10, 2026. It is a starting point for review. The live entry point is [launch/stellar_ai/fleet.sbatch](launch/stellar_ai/fleet.sbatch). See the [run guide](launch/stellar_ai/) for a preview without Slurm.

## Where to start the comparison

| Starting point | What the comparison includes |
| --- | --- |
| [PR #3 head, 3225bd2](https://github.com/mattebaughman/fusion_miniapp/commit/3225bd222b2a0a0e293e58029ac014d4b2f2e88b) | Only the aggregation and changes described below. Use this for the first review. |
| [dev, bc4ccc7](https://github.com/mattebaughman/fusion_miniapp/commit/bc4ccc7822c61587f5f51a129c9d3277abf2a1c4) | Also includes PR #3's AUTONMI v0.1.0 migration. |
| [main, 3aa50e8](https://github.com/mattebaughman/fusion_miniapp/commit/3aa50e8a678c49961900b6174ac12c93b8c62f92) | Also includes the previous development history, including async campaigns, instrumentation, the first StellarAI launcher and existing laptop reference results. |

These are the revisions at branch creation. PR #3 descends from `dev`. The tree of `main` matches the earlier AUTONMI layer commit `c42c7c2`. The evaluator key correction is already in the history at `3c059c6`. No duplicate patch is needed.

```bash
git fetch origin stellar_ai
git log --oneline 3225bd2..origin/stellar_ai
git diff --stat 3225bd2 origin/stellar_ai
git diff 3225bd2 origin/stellar_ai -- src tests knobs
```

## Proposed review order

1. **Record integrity and GPU placement.** Review [record.py](src/fusion_miniapp/record.py), [layer_autonmi.py](src/fusion_miniapp/layer_autonmi.py) and [merge_records.py](src/fusion_miniapp/merge_records.py) together. A Dragon shutdown could leave the preliminary record in the final filename. The base record now goes to `run_record.partial.json` until the framework verdict is assembled. The final rename publishes the complete record. The merger rejects both checkpoint-only inputs and old records missing their AUTONMI section. An interrupted run with a final verdict keeps its existing status semantics. The [CUDA smoke overlay](knobs/machines/stellar_ai_autonmi.yaml) enables worker placement for AUTONMI without changing the other layers.
2. **Fleet and workload launchers.** [suite.py](launch/stellar_ai/suite.py) starts the fleet, takes snapshots, dispatches one workload and stops the servers. [shards](launch/stellar_ai/shards/) supports a Slurm control and Dragon supervisors. [pernode](launch/stellar_ai/pernode/) runs one Dragon runtime per host. [global_runtime](launch/stellar_ai/global_runtime/) runs a single distributed application and checks routing and worker placement. The two independent layouts share the shard inventory reader. The existing single-node and model-job launchers remain available.
3. **Measurement and recovery.** [evidence](launch/stellar_ai/evidence/) indexes native vLLM logs, checks counter resets, correlates solver completions and validates source records. [decode](launch/stellar_ai/decode/) adds optional bounds from instrumented CUDA forwards. Review the distinction between native per-second estimates and observed simultaneous forward intervals before selecting a reporting default.
4. **Serving-only load.** [refill](launch/stellar_ai/refill/) reuses miniapp prompts to measure the model service. Keep its concurrency and throughput separate from campaign results. This directory and the suite's refill option can be evaluated independently of the application layouts.

## What changed from the experiment directories

- The December 3 per-forward tracer is opt-in. Its Python import hook is isolated to the vLLM processes.
- The December 7–8 fleet, capacity, placement and telemetry code now uses the current checkout, a private run directory, named environments and the allocation's host order.
- The December 9–10 launch profiles retain tagged64, the dense b1 and b3 geometries, and the C1–C6 runtime comparisons. The longer E3 run used the same 812 campaigns, four populations and two workers per population per GPU as b3. Set the time budget separately with `--seconds`. Historical b1 used an older application stack. Running that geometry here compares launchers on the current code.
- One invocation runs one selected workload. Dated multi-phase scheduling, retries tied to reservations, operator queues, immutable release checks and account details were removed. Standalone Super model stress tests, unrelated scientific applications, dependency source trees, wheels, caches, weights and raw results stay outside this branch.

## Dependency decisions for a merge

The repository retains [PR #3's pins](requirements-autonmi.txt). The later experiments also used AUTONMI 0.1.1 at `56da705` with Flowgentic 0.7.1 and at `75f11bb` with Flowgentic 0.7.2. Select the supported pair before changing the default pin. A warning about a different AUTONMI commit is expected for those environments. Merging records requires a verifiable framework revision, so use a checkout or a VCS installation that records the commit.

The multi-host trials used a site build of Dragon 0.15.0+3d084ae94 with a TCP transport correction and compatible RaDEX libraries. The corrected writer makes an owned copy of the payload before handing it to the asynchronous socket writer. The version string alone did not distinguish the installations. Run `python launch/stellar_ai/runtime_info.py --check-transport` in the chosen Dragon environment to compare against the historical module or its reviewed copy operation. A different implementation needs independent validation. This check does not install or modify dependencies.

## Validation before a merge

Run both suites from a clean checkout in the campaign environment.

```bash
python -m pytest -q tests
python -m pytest -q launch/stellar_ai
```

Checks during branch assembly on December 14, 2026 covered the following.

| Check | Result |
| --- | --- |
| Core tests in the PR #3 environment, split into groups on CPU nodes | 360 passed. The CUDA and Apple MPS tests skipped. |
| StellarAI launcher and measurement tests | 47 passed, including fixture services, interrupted merges, partial records and log replay. |
| Four async fixture campaigns on each later AUTONMI revision | Passed on both `56da705` and `75f11bb` with the stub model. |
| Historical single-runtime C1 and C4 | Both 20-node replays passed. Endpoint pin counts matched across the 160 servers in each run. |
| Historical sharding and evidence | All 160 assignments matched in each of tagged64, b3 and b1. The tagged64 reducer verified 160 source records and 10,240 completed campaigns. |

Archived runs validate the readers and placement calculations. The combined launch path still needs a fresh live test.

Start with a small one-node application and then a two-node Dragon run. Check that the application finishes without failed campaigns, GPU placements match the plan, every expected server reports work and the fleet stops cleanly. Repeat a timed stop and inspect partial records before trying a larger allocation.
