"""CPU-only launcher tests. No Slurm, network, CUDA, or Dragon installation needed."""

from contextlib import redirect_stdout
from io import StringIO
import json
import subprocess
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from collect import collect
from inputs import inventory
from node import app_command, write_json
from progress import last_tick
from run import arguments, command, finish, main, plan_run, preflight


class ShardTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.job, self.attempt = root / "job", root / "attempt1"
        (self.job / "fleet").mkdir(parents=True)
        (self.job / "node-tmp.txt").write_text(str(root / "node"))
        urls = []
        for host in ("a", "b", "c"):
            fleet = self.job / "nodes" / host / "fleet"
            fleet.mkdir(parents=True)
            block = [f"http://{host}:{port}" for port in (8100, 8101)]
            (fleet / "endpoints").write_text("\n".join(block))
            write_json(fleet.parent / "hardware.json", dict(cpus=list(range(10)), visible_devices=["3", "0"]))
            urls += block
        (self.job / "fleet/endpoints").write_text("\n".join(urls))
        self.args = ["--job", str(self.job), "--out", str(self.attempt), "--hosts", "c,a"]

    def test_selection_and_pinning(self):
        args = arguments(self.args + ["--first", "17"])
        plan, pins = plan_run(args)
        self.assertEqual(list(plan["nodes"]), ["c", "a"])
        self.assertEqual([row["first_campaign"] for row in plan["assignments"]], [17, 81, 145, 209])
        self.assertEqual(list(pins["pinned_per_server"].values()), [320] * 4)
        self.assertEqual([row["cpus"] for row in plan["assignments"][:2]], [[4, 5, 6], [7, 8, 9]])
        self.assertEqual([row["visible_gpu"] for row in plan["assignments"][:2]], ["3", "0"])
        self.assertEqual(command(args, plan, 100)[0], "srun")
        self.assertIn("--overlap", command(args, plan, 100))
        cmd = app_command(plan, plan["assignments"][0], self.attempt)
        self.assertIn("fusion_miniapp.layer_autonmi", cmd)
        self.assertEqual(cmd[cmd.index("--runtime") + 1], "local")

    def test_dense_dragon_dry_run(self):
        args = self.args + ["--launcher", "dragon", "--campaigns", "812", "--populations", "4",
                            "--workers", "2", "--short-context", "--dry-run"]
        with redirect_stdout(StringIO()) as stream:
            self.assertEqual(main(args), 0)
        self.assertIn("-m dragon -w slurm -N 2 --hostlist c,a", stream.getvalue())
        self.assertIn('"hosted_agents": 16240', stream.getvalue())
        self.assertFalse(self.attempt.exists())
        with self.assertRaisesRegex(ValueError, "exceeds"):
            plan_run(arguments(args + ["--max-num-seqs", "4059"]))

    def test_bad_membership(self):
        for hosts in (["b", "b"], ["z"], []):
            with self.assertRaises(ValueError):
                inventory(self.job, hosts)
        path = self.job / "fleet/endpoints"
        urls = path.read_text().splitlines()
        for bad in ([urls[1], urls[0], *urls[2:]], [urls[0], *urls], [urls[0], urls[2], urls[1], *urls[3:]]):
            path.write_text("\n".join(bad))
            with self.assertRaises(ValueError):
                inventory(self.job)

    def test_preflight_offline_with_startup_logs(self):
        args = arguments(self.args)
        plan, pins = plan_run(args)
        fixture = self.job / "responses.json"
        responses = {}
        for item in plan["assignments"]:
            log = self.job / "nodes" / item["host"] / "fleet" / f"vllm-{item['index']}.log"
            log.write_text("non-default args: {'max_num_seqs': 4096}\n")
            responses[item["endpoint"]] = {
                "models": {"data": [{"id": "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4",
                                     "max_model_len": 32768}]},
                "metrics": 'vllm:cache_config_info{kv_cache_max_concurrency="512",num_gpu_blocks="1024"} 1',
            }
        write_json(fixture, responses)
        run = subprocess.run

        def offline(command, **kwargs):
            return run([*command, "--fixture", str(fixture)], capture_output=True, **kwargs)

        with patch("subprocess.run", side_effect=offline):
            preflight(args, plan, pins)
        report = json.loads((self.attempt / "selected-fleet/kv-capacity.json").read_text())
        self.assertTrue(report["passed"])
        self.assertEqual(set(report["servers"]), set(pins["pinned_per_server"]))
        self.assertFalse(any(path.is_symlink() for path in self.attempt.rglob("*")))

    def test_preflight_cleanup_on_failure(self):
        args = arguments(self.args)
        plan, pins = plan_run(args)
        with patch("subprocess.run", side_effect=RuntimeError("capacity")):
            with self.assertRaisesRegex(RuntimeError, "capacity"):
                preflight(args, plan, pins)
        self.assertFalse(any(path.is_symlink() for path in self.attempt.rglob("*")))
        self.assertEqual(json.loads((self.attempt / "selected-fleet/pinned.json").read_text()), pins)

    def test_partial_and_complete_records(self):
        plan, _ = plan_run(arguments(self.args))
        self.attempt.mkdir()
        write_json(self.attempt / "dev-plan.json", plan)
        for row in plan["assignments"]:
            self.assertFalse(collect(self.attempt)["complete"])
            shard = self.attempt / "out" / row["host"] / f"shard-{row['index']}"
            (shard / "run").mkdir(parents=True)
            write_json(shard / "status.json", {**row, "exit_code": 0})
            record = {"status": "pass", "counts": {"agents": 64, "agents_requested": 64, "agents_failed": 0},
                      "knobs": {"agents": {"first": row["first_campaign"], "count": 64}},
                      "autonmi": {"ok": True}}
            write_json(shard / "run/run_record.json", record)
        summary = collect(self.attempt)
        self.assertTrue(summary["complete"])
        self.assertEqual(summary["totals_over_available_records"]["campaigns_completed"], 256)
        record["knobs"]["agents"]["first"] = 0  # Simulate a duplicate campaign block.
        write_json(shard / "run/run_record.json", record)
        self.assertFalse(collect(self.attempt)["complete"])
        write_json(shard / "run/run_record.json", {"status": "interrupted"})
        self.assertFalse(collect(self.attempt)["complete"])

    def test_completion_requires_a_passing_merge_with_verified_rows(self):
        args = arguments(self.args)
        plan, _ = plan_run(args)
        self.attempt.mkdir()
        write_json(self.attempt / "dev-plan.json", plan)
        for row in plan["assignments"]:
            shard = self.attempt / "out" / row["host"] / f"shard-{row['index']}"
            (shard / "run").mkdir(parents=True)
            write_json(shard / "status.json", {**row, "exit_code": 0})
            write_json(shard / "run/run_record.json", dict(status="pass", autonmi={"ok": True},
                       counts=dict(agents=64, agents_requested=64, agents_failed=0),
                       knobs=dict(agents=dict(first=row["first_campaign"], count=64))))
        summary = self.attempt / "dev_summary.json"

        def merge(cmd, **kwargs):
            self.assertTrue(kwargs["check"])
            self.assertFalse(json.loads(summary.read_text())["complete"])
            if status is None:
                raise subprocess.CalledProcessError(1, cmd)
            write_json(self.attempt / "out/run_record.json", dict(status=status, results_sha256=digest))

        for status, digest, ok in (("pass", "b" * 64, True), ("pass", None, False),
                                   ("fail", "b" * 64, False), (None, None, False)):
            with self.subTest(status=status, digest=digest), patch("subprocess.run", side_effect=merge):
                if status is None:
                    with self.assertRaises(subprocess.CalledProcessError):
                        finish(args, 0, 0)
                else:
                    self.assertEqual(finish(args, 0, 0), 0 if ok else 1)
                self.assertIs(json.loads(summary.read_text())["complete"], ok)

    def test_progress_excludes_after_stop_and_partial_scrapes(self):
        plan, _ = plan_run(arguments(self.args))
        self.attempt.mkdir()
        write_json(self.attempt / "dev-plan.json", plan)
        with (self.attempt / "progress.jsonl").open("w") as output:
            for t, servers, tokens, stopped in ((1, 4, 0, False), (3, 4, 20, False), (5, 2, 75, False), (7, 4, 80, True)):
                fleet = dict(servers_read=servers, running=5, waiting=0, generation_tokens_since_start=tokens,
                             prompt_tokens_since_start=50, requests_finished_since_start=20, preemptions_since_start=0)
                output.write(json.dumps(dict(t=t, after_stop=stopped, shards_fresh=4, agents_live=1280,
                                             model_requests_open=99, fleet=fleet)) + "\n")
        summary = collect(self.attempt)["progress"]
        self.assertEqual(summary["full_fleet_scrapes"], 2)
        self.assertEqual(summary["all_live_window"]["generated_tokens_per_s"], 10)
        log = self.attempt / "campaign.log"
        log.write_text("5.1 agents live=2 model_requests_open=1 queued=0 decoding_at_servers=- done=3\n")
        self.assertEqual(last_tick(log), (5.1, [2, 1, 0, None, 3]))


if __name__ == "__main__":
    unittest.main()
