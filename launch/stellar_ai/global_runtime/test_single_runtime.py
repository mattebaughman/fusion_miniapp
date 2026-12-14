"""Offline checks of the launcher, node-local registration and native evidence."""
import json
from pathlib import Path
import unittest
from tempfile import TemporaryDirectory
import zlib

if __package__:
    from . import single_runtime as runtime
else:
    import single_runtime as runtime


class SingleRuntimeTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.job = self.root / "job"
        self.out = self.root / "run"
        self.out.mkdir()

    def fleet(self, size=2):
        hosts = [f"node{i}" for i in range(size)]
        for host in hosts:
            node = self.job / "nodes" / host
            (node / "fleet").mkdir(parents=True)
            (node / "fleet/endpoints").write_text("\n".join(runtime.endpoints([host])))
            runtime.save(node / "hardware.json", {"host": host, "cpus": list(range(96)),
                                                  "visible_devices": list(range(8))})
        (self.job / "fleet").mkdir()
        (self.job / "fleet/endpoints").write_text("\n".join(runtime.endpoints(hosts)))

    def test_c4_shape(self):
        self.fleet(20)
        plan = runtime.plan(self.job, "c4-main8")
        self.assertEqual((plan["populations"], plan["campaigns"], plan["cuda_evaluations"]), (160, 1280, 40960))
        pins = plan["pinned"]
        self.assertEqual((pins["min"], pins["max"], sum(pins["pinned_per_server"].values())), (27, 59, 6400))
        self.assertEqual(plan["client_endpoints"], runtime.endpoints(plan["hosts"]))

    def test_inconsistent_manifest(self):
        self.fleet()
        (self.job / "nodes/node1/fleet/endpoints").write_text("http://node0:8100")
        with self.assertRaisesRegex(ValueError, "manifest"):
            runtime.plan(self.job, "c4-main8")

    def test_local_routing_and_placement(self):
        self.fleet()
        plan = runtime.plan(self.job, "c6-local180")
        plan["nonce"] = "test"
        self.assertEqual(plan["client_endpoints"], runtime.endpoints(["127.0.0.1"]))
        pins = list(plan["pinned"]["pinned_per_server"].values())
        self.assertEqual(len(pins), 16)
        self.assertEqual(pins[:8], pins[8:])
        self.assertGreaterEqual(sum(pins), plan["campaigns"] * 5)
        tmp = self.root / "local"
        (tmp / "mps/pipe").mkdir(parents=True)
        counter = runtime.prepare_output(self.out, plan, tmp)
        self.assertEqual(counter.parent, tmp)
        self.assertEqual((self.out / "out" / runtime.COUNTER_NAME).readlink(), counter)
        self.assertEqual([f.name for f in (self.out / "ep").iterdir()], ["endpoints"])
        command = runtime.command(self.job, self.out, plan, "^net$")
        self.assertIn("--no-vllm-metrics", command)
        self.assertIn(str(self.job / "fleet/api-key"), command)

    def test_failed_role_only_reads_complete_lines(self):
        (self.out / "app").mkdir()
        path = self.out / "app/agents-p000.jsonl"
        offsets = {}
        path.write_text('{"status":"failed","error":"bad","agent_id":"a0/generator"}')
        self.assertIsNone(runtime.failed_role(self.out, offsets))
        with path.open("a") as stream:
            stream.write("\n")
        self.assertEqual(runtime.failed_role(self.out, offsets), "a0/generator")
        self.assertIsNone(runtime.failed_role(self.out, offsets))

    def test_physical_counter_reset(self):
        urls = runtime.endpoints(["node0"])
        (self.out / "physical-endpoints").write_text("\n".join(urls))
        for index, stage in enumerate(("before", "after"), 1):
            frames = {url: {"time": index, "process_start": 1, "tokens": index, "requests": index,
                            "host_gpu_uuids": list(range(8))} for url in urls}
            runtime.save(self.out / f"physical-{stage}.json", frames)
        request = {"hosts": ["node0"]}
        self.assertEqual(len(runtime.physical_deltas(self.out, request)), 8)
        frames[urls[0]]["process_start"] = 2
        runtime.save(self.out / "physical-after.json", frames)
        with self.assertRaisesRegex(ValueError, "same-process"):
            runtime.physical_deltas(self.out, request)

    def test_duplicate_campaign(self):
        (self.out / "out").mkdir()
        row = {"agent_id": "a0", "fixture": 0, "n_sims": 32, "devices": {"cuda": 32}, "touch_checks": {"pass": 32}}
        (self.out / "out/agents.jsonl").write_text((json.dumps(row) + "\n") * 2)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            runtime.verify_campaigns(self.out, {"hosts": ["node0"], "campaigns": 64})

    def test_native_receipts(self):
        self.fleet(1)
        request = runtime.plan(self.job, "c4-main8")
        identity = dict(job="test", nonce="mock")
        request.update(identity)
        runtime.save(self.out / "postflight.json", dict(identity, profile=request["profile"], stopped=False,
                     abort_reason=None, launcher_exit_code=-9, post_record_teardown=True))
        runtime.save(self.out / "runtime-membership.json", dict(identity, runtime_slurm_job_id="test",
                     nodes=[{"host": "node0", "huid": "1"}]))
        runtime.save(self.out / "native-exit.json", {"nonce": "mock", "exit_code": 0})
        runtime.save(self.out / "gpu-placement.json", {"read": True, "srun_exit_code": 0,
                     "per_host": {"node0": 64}, "total": 64})
        record = {"status": "pass", "run": {"slurm_job_id": "test", "miniapp_git": {}},
                  "sim": "real", "llm": "openai", "agent_layer": "autonmi", "campaign_mode": "async",
                  "autonmi": {"runtime": "dragon", "ok": True, "failed_checks": [], "populations": 8,
                              "workers_per_population": 8, "versions": {}},
                  "counts": {"agents_requested": 64, "agents": 64, "agents_failed": 0, "sims": 2048,
                             "expected_per_agent": {"sims": 32}, "failed_agent_processes": []},
                  "llm_service": {"calls": 1024, "errors": 0}, "devices": {"cuda": 2048},
                  "versions": {"flowgentic": "test", "dragonhpc": "test"},
                  "knobs": {"llm": {"model": runtime.MODEL}, "workers": {"gpu_per_worker": True}}}
        (self.out / "out").mkdir()
        runtime.save(self.out / "out/run_record.json", record)
        self.assertEqual(runtime.verify_native(self.out, request)["campaigns_completed"], 64)
        record["devices"]["cuda"] -= 1
        runtime.save(self.out / "out/run_record.json", record)
        with self.assertRaisesRegex(ValueError, "scientific acceptance"):
            runtime.verify_native(self.out, request)
        runtime.save(self.out / "gpu-placement.json", {"read": True, "srun_exit_code": 0,
                     "per_host": {"node0": 63}, "total": 64})
        with self.assertRaisesRegex(ValueError, "worker registrations"):
            runtime.verify_native(self.out, request)

    def test_sampled_routes(self):
        urls = runtime.endpoints(["node0", "node1"])
        config = {"populations": 1, "population": {"model": {"endpoints": urls}}}
        knobs = {"agents": {"count": 1, "first": 0}, "campaign": {"slots": 2}, "llm": {"mode": "openai"}}
        runtime.save(self.out / "campaign.json", {"config": config, "knobs": knobs})
        folder = self.out / "otel/p000"
        folder.mkdir(parents=True)
        idx = zlib.crc32(b"a0/generator") % 16
        resource = {"autonmi.population": "p000", "service.name": "autonmi", "service.instance.id": "node0/worker"}
        attr = {"gen_ai.operation.name": "chat", "gen_ai.conversation.id": "a0/generator",
                "gen_ai.response.id": "sample", "server.address": f"node{idx // 8}", "server.port": 8100 + idx % 8}
        for expected in ("consistent_sample", "contradicted"):
            (folder / "spans.jsonl").write_text(json.dumps({"resource": {"attributes": resource}, "attributes": attr}))
            self.assertEqual(runtime.routes.process(self.out)["route_evidence"], expected)
            attr["server.port"] += 1


if __name__ == "__main__":
    unittest.main()
