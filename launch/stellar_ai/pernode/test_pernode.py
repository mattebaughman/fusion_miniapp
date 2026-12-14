"""Offline checks of per-node slicing, source coverage and graceful stop classification."""
import importlib.util
import json
from pathlib import Path

import pytest

from pernode_node import build_command, write_json
from pernode_records import host_row, merge_inputs, summarize

# The adjacent GPU sharding launcher is also named run.py.
spec = importlib.util.spec_from_file_location("pernode_launcher", Path(__file__).with_name("run.py"))
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


@pytest.fixture
def fleet(tmp_path):
    job = tmp_path / "job"
    (job / "fleet").mkdir(parents=True)
    (job / "node-tmp.txt").write_text(str(tmp_path / "local"))
    endpoints = []
    for name in ("a", "b", "c"):
        node = job / "nodes" / name
        (node / "fleet").mkdir(parents=True)
        block = [f"http://{name}:{port}" for port in (8100, 8101)]
        endpoints.extend(block)
        (node / "fleet/endpoints").write_text("\n".join(block))
        write_json(node / "hardware.json", dict(cpus=list(range(8)), visible_devices=["2", "3"]))
    (job / "fleet/endpoints").write_text("\n".join(endpoints))
    return ["--job", str(job), "--out", str(tmp_path / "attempt"), "--hosts", "c,a", "--campaigns", "32"]


def test_per_host_affinity_and_slices(fleet, tmp_path, capsys):
    overlay = tmp_path / "extra.yaml"
    overlay.write_text("agents: {first: 17}\ncampaign: {slots: 3}\n")
    argv = fleet + ["--knobs", str(overlay)]
    args = launcher.arguments(argv)
    plan, pins = launcher.plan_run(args)
    assert plan["campaigns_per_node"] == 16 and plan["hosts"] == ["c", "a"]
    for i, name in enumerate(plan["hosts"]):
        item = plan["per_node"][name]
        assert item["first"] == 17 + 16 * i and item["slice"] == f"{i}/2"
        assert sum(pins["pinned_per_server"][url] for url in item["endpoints"]) == 16 * 6
        node = args.out / "out" / name
        cmd = build_command(plan, name, node)
        assert cmd[1:4] == ["-m", "dragon", "-s"]
        assert cmd[cmd.index("--endpoints-file") + 1] == str(node / "fleet/endpoints")
        assert cmd[cmd.index("--slice") + 1] == f"{i}/2"
    assert launcher.main(argv + ["--dry-run"]) == 0
    assert "--ntasks-per-node=1" in capsys.readouterr().out
    assert not args.out.exists()


def test_reject_unbalanced_or_oversubscribed(fleet):
    with pytest.raises(ValueError, match="divide evenly"):
        launcher.plan_run(launcher.arguments(fleet + ["--populations", "3"]))
    with pytest.raises(ValueError, match="exceed"):
        launcher.plan_run(launcher.arguments(fleet + ["--short-context", "--max-num-seqs", "3"]))


@pytest.mark.parametrize("filename", ["run_record.json", "run_record.partial.json"])
def test_limited_record_never_merged(fleet, filename):
    args = launcher.arguments(fleet)
    plan, _ = launcher.plan_run(args)
    node = args.out / "out/c"
    (node / "run").mkdir(parents=True)
    write_json(node / "status.json", dict(stop_reason="phase time limit", console_crash_seen=True,
                                         stop_epoch_s=100, crash_epoch_s=102.5, exit_code=255))
    write_json(node / "run" / filename, dict(status="interrupted", counts={"agents_failed": 4}))
    summary = summarize(args.out, ["c"])
    assert summary["ok"] and not summary["all_passed"]
    assert summary["records_partial"] == summary["records_limited"] == 1
    assert summary["records_clean"] == 0
    assert summary["dragon_crash_after_stop"]["seconds_min"] == 2.5
    assert summarize(args.out, plan["hosts"])["hosts_without_record"] == ["a"]
    assert launcher.collect(args, plan, 0) == 1
    assert not (args.out / "out/run_record.json").exists()


def test_signal_and_crash_before_stop(tmp_path):
    node = tmp_path / "out/a"
    (node / "run").mkdir(parents=True)
    write_json(node / "status.json", dict(stop_reason="signal", console_crash_seen=True,
                                         stop_epoch_s=120, crash_epoch_s=100))
    write_json(node / "run/run_record.partial.json", dict(status="interrupted"))
    row, _ = host_row(tmp_path, "a")
    assert row["ok"] and row["verifier_path"].startswith("rejected")
    assert summarize(tmp_path, ["a"])["crash_not_after_stop"] == ["a"]


def test_final_record_wins_and_all_hosts_required(fleet):
    args = launcher.arguments(fleet)
    plan, _ = launcher.plan_run(args)
    for h in plan["hosts"]:
        node = args.out / "out" / h
        (node / "run").mkdir(parents=True)
        write_json(node / "status.json", dict(exit_code=0))
        write_json(node / "run/run_record.partial.json", dict(status="interrupted"))
        write_json(node / "run/run_record.json", dict(status="pass", counts={"agents_failed": 0},
                   autonmi={"ok": True}, run={"host": h}, knobs={"agents": plan["per_node"][h]}))
    assert len(merge_inputs(args.out, plan)) == 2
    assert summarize(args.out, plan["hosts"])["all_passed"]
    plan["per_node"]["c"]["first"] += 1
    with pytest.raises(ValueError, match="range"):
        merge_inputs(args.out, plan)


def test_preflight_removes_links_on_failure(fleet, monkeypatch):
    args = launcher.arguments(fleet)
    plan, pins = launcher.plan_run(args)
    args.out.mkdir()

    def refuse(cmd, **kwargs):
        assert cmd[1].endswith("check_kv_capacity.py")
        assert (args.out / "fleet/api-key").is_symlink()
        assert (args.out / "nodes/c").is_symlink()
        assert not (args.out / "nodes/b").exists()
        raise RuntimeError("capacity refusal")

    monkeypatch.setattr(launcher.subprocess, "run", refuse)
    with pytest.raises(RuntimeError, match="capacity refusal"):
        launcher.preflight(args, plan, pins)
    assert not any(p.is_symlink() for p in args.out.rglob("*"))


def test_plan_matches_framework_when_installed(fleet):
    affinity = pytest.importorskip("flowgentic.fleet").AgentAffinity()
    layer = pytest.importorskip("fusion_miniapp.layer_autonmi")
    args = launcher.arguments(fleet)
    plan, pins = launcher.plan_run(args)
    by_server = dict.fromkeys(pins["pinned_per_server"], 0)
    for host in plan["hosts"]:
        node = args.out / "out" / host
        cmd = build_command(plan, host, node)
        config = layer.load_knobs(layer.parse(cmd[cmd.index("--preset"):]))
        first, count = config["agents"]["first"], config["agents"]["count"]
        urls = plan["per_node"][host]["endpoints"]
        for i in range(first, first + count):
            for role in layer.agent_names(config):
                by_server[urls[affinity.choose(f"a{i}/{role}", urls)]] += 1
    assert pins["pinned_per_server"] == by_server
