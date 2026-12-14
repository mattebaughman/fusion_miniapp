"""Offline checks, including a short loopback sweep against the miniapp's fake vLLM."""
import argparse
import asyncio
import json
from pathlib import Path
import runpy

import pytest

import refill


def test_tier_boundaries_and_fixed_profile():
    for index, (name, levels, ramp, seconds) in enumerate(refill.TIERS):
        assert refill.choose_tier("adaptive", seconds) == (name, levels, ramp)
        if index:
            assert refill.choose_tier("adaptive", refill.TIERS[index - 1][3] - 1)[0] == name
    assert refill.choose_tier("knee", 3500) == ("knee", (512,), 30)
    with pytest.raises(ValueError):
        refill.choose_tier("adaptive", 329)
    with pytest.raises(ValueError):
        refill.choose_tier("full", 3499)


def fleet(job, urls):
    (job / "fleet").mkdir()
    (job / "fleet/endpoints").write_text("\n".join(urls))
    (job / "fleet/api-key").write_text("local-test-value")
    for i, url in enumerate(urls):
        node = job / "nodes" / f"node{i}" / "fleet"
        node.mkdir(parents=True)
        (node / "endpoints").write_text(url)


def test_custom_levels():
    assert refill.custom_levels("1,4,8") == (1, 4, 8)
    for text in ("0", "", "1,1", "5,3", "1,xyz"):
        with pytest.raises(argparse.ArgumentTypeError):
            refill.custom_levels(text)


def test_inventory(tmp_path):
    urls = ["http://localhost:8001", "http://localhost:8002"]
    fleet(tmp_path, urls)
    assert refill.endpoints(tmp_path) == urls
    assert refill.endpoints(tmp_path, "node0") == urls[:1]
    with pytest.raises(ValueError):
        refill.endpoints(tmp_path, "missing")
    path = tmp_path / "nodes/node0/fleet/endpoints"
    path.write_text(urls[1])
    with pytest.raises(ValueError, match="multiple"):
        refill.endpoints(tmp_path)
    path.unlink()
    with pytest.raises(ValueError, match="missing"):
        refill.endpoints(tmp_path)
    (tmp_path / "fleet/endpoints").write_text("http://user:password@localhost:8002")
    with pytest.raises(ValueError, match="credentials"):
        refill.endpoints(tmp_path)


def test_metrics_and_reset():
    sample = refill.parse_metrics(
        'vllm:num_requests_running{engine="1"} 4\n'
        'vllm:num_requests_running{engine="2"} 6\n'
        'vllm:num_requests_waiting 0\n'
        'vllm:kv_cache_usage_perc 0.6\n'
        'vllm:prompt_tokens_total 20\n'
        'vllm:generation_tokens_total 10\n'
    )
    assert sample["running"] == 10
    client = argparse.Namespace(window=[(2, 0.5, 20)], errors=0)
    row = refill.summarize(client, [(1, sample), (2, dict(sample, generation=0)), (3, sample)], 1, 3)
    assert not row["qualified"]
    assert row["counter_resets"] == ["generation"]
    assert row["server_gen_tok_s"] is None
    assert row["preemptions"] is None
    with pytest.raises(ValueError):
        refill.parse_metrics("vllm:generation_tokens_total 0")
    with pytest.raises(ValueError):
        refill.parse_metrics("vllm:num_requests_waiting NaN")


def run_fixture(tmp_path, fail):
    fake = runpy.run_path(str(Path(__file__).resolve().parents[3] / "tests/fake_vllm.py"))["FakeVllm"]
    args = argparse.Namespace(job=tmp_path, model="stand-in", host=None, out=tmp_path / "trial",
                              profile="custom", levels=(1, 2), ramp_s=0.05, warm_s=0.5, measure_s=0.2,
                              budget_s=15, ready_s=5)
    with fake(api_key="local-test-value", fail=lambda body: fail, latency_s=0.002) as server:
        fleet(tmp_path, [server.url])
        rc = asyncio.run(refill.benchmark(args))
        assert server.bodies
        assert "reply with a JSON list" in server.bodies[0]["messages"][-1]["content"]
        assert server.bodies[0]["chat_template_kwargs"] == {"enable_thinking": False}
        raw = (args.out / "summary.json").read_text()
        assert "local-test-value" not in raw
        return rc, json.loads(raw)


def test_fleet_sweep(tmp_path):
    rc, summary = run_fixture(tmp_path, False)
    assert rc == 0 and summary["status"] == "complete"
    assert [r["requests_per_endpoint"] for r in summary["levels"]] == [1, 2]
    assert all(r["qualified"] and r["client_gen_tok_s"] > 0 for r in summary["levels"])


def test_probe_failure(tmp_path):
    rc, summary = run_fixture(tmp_path, True)
    assert rc and summary["status"] == "not_admitted"
    assert summary["phase"] == "readiness" and summary["levels"] == []
