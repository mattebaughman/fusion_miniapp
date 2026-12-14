# One Dragon runtime per host

Inside an existing Slurm allocation, one overlapping `srun` step places a
supervisor on every selected model host. Each supervisor starts one
`python -m dragon -s` launcher. All populations on that host share its model
endpoints. The application assigns contiguous campaign ranges with `--slice`.
No launcher spans hosts.

Prepare the same fleet as [the GPU shard launcher](../shards/). Set `JOB` to
the shared fleet directory and `OUT` to a **new** shared attempt directory,
for example `$JOB/phases/pernode/attempt1`. Use a Python environment with the
miniapp, AUTONMI, Flowgentic and Dragon installed. From the checkout root run

```bash
python launch/stellar_ai/pernode/run.py --job "$JOB" --out "$OUT" \
    --populations 8 --workers 2 --dry-run
```

The dry run prints all commands without writing files or contacting servers.
Remove `--dry-run` to launch on the existing allocation. The default is 64
campaigns per host. An explicit `--campaigns N` sets the **total** across all
selected hosts. It must divide evenly across hosts and the requested
populations per host. Workers are per population. Use `--hosts` for an
ordered, comma-separated subset. The node-local scratch path comes from
`JOB/node-tmp.txt` or `--node-tmp`. Each node needs a running MPS daemon
under that root.

The launcher computes Flowgentic affinity over each host's endpoint list and
checks sequence and full-context KV capacity before starting. The
`--short-context` option relaxes only the full-context check. Runtime limits
can be set with `--seconds`. Creating `OUT/stop-pernode` requests a stop.
Leave time for the application to persist its records and exit after a stop
(default grace 90 seconds, followed by group shutdown if necessary).

`OUT/pernode-plan.json` and `OUT/pinned.json` record the planned layout.
`OUT/out/<host>/run` holds the original application files. The summary in
`OUT/pernode_summary.json` distinguishes complete records, partial records
(including `run_record.partial.json`) and missing records. A requested stop
can satisfy the harness field `ok` even with partial output. A signal alone
cannot qualify a partial record for the limited timed-stop assessment.
Crash timing and failed campaign counts are reported separately.

The merger runs only when every host has a final AUTONMI record matching
its planned host and range. Inspect `OUT/out/run_record.json` for the merged
status. The controller exits zero only for a clean run with verified campaign
rows. Run the offline checks with `python -m pytest -q launch/stellar_ai/pernode`.
