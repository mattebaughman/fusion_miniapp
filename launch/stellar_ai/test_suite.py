"""CPU tests for fleet lifecycle, dispatch, inventory, and resource sampling."""
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Event
from types import SimpleNamespace

import pytest

import sample
import suite


@pytest.mark.parametrize("layout,options,driver", [
    ("global", ["--profile", "c4-main8"], "single_runtime.py"),
    ("shards", ["--launcher", "dragon"], "run.py"),
    ("pernode", ["--populations", "8"], "run.py"),
    ("refill", ["--budget-s", "600"], "refill.py"),
])
def test_suite_dry_run(tmp_path, layout, options, driver):
    job = tmp_path / "shared path"
    preview = subprocess.check_output([sys.executable, suite.__file__, "--dry-run", "--nodes", "20",
                                       "--cpus", "96", "--job", str(job), layout, *options], text=True)
    plan = json.loads(preview)
    assert "--ntasks=20" in plan["fleet"] and "--gres=gpu:8" in plan["fleet"]
    app = plan["application"]
    assert Path(app[1]).name == driver and app[-2:] == options
    assert str(job / "phases" / layout / "attempt1") in app and not job.exists()


def test_preflight_refuses_unsafe_output_and_unsupported_shape(tmp_path):
    with pytest.raises(ValueError):
        suite.commands(tmp_path, "shards", ["--out", "elsewhere"], ["a"], 8, 96)
    with pytest.raises(ValueError):
        suite.commands(tmp_path, "global", [], ["a"], 4, 96)


# Emulate two independently placed per-GPU services. No srun, external endpoints or GPUs.
FLEET = """
import json, os, time
from pathlib import Path
job = Path.cwd() / "job"
assert (job / "fleet/api-key").read_text().strip()
assert (job / "fleet/api-key").stat().st_mode & 0o077 == 0
for h in ("second","first"):
    node = job / "nodes" / h
    (node / "fleet").mkdir(parents=True)
    (node / "hardware.json").write_text(json.dumps(dict(host=h,visible_devices=["0"])))
    (node / "fleet/endpoints").write_text("http://" + h + ":8100")
    (node / "ready").touch()
while not (job / "stop-fleet").exists():
    time.sleep(.01)
"""
APP = """
from pathlib import Path
job = Path.cwd() / "job"
assert (job / "fleet/endpoints").read_text().splitlines() == ["http://first:8100","http://second:8100"]
assert (job / "fleet/api-key").exists()
assert not (job / "stop-fleet").exists()
(job / "ran").touch()
"""


@pytest.mark.parametrize("exit_code", [0, 3])
def test_suite_reaps_servers_keeps_client_status_and_removes_key(tmp_path, monkeypatch, exit_code):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    snapshots = []
    monkeypatch.setattr(suite, "snapshot", lambda job, phase, tag: snapshots.append(tag))
    args = SimpleNamespace(layout="shards", job=tmp_path / "job", gpus=1, ready_timeout=10, decode_events=False)
    old = os.umask(0o077)
    try:
        result = suite.run(args, ["first", "second"], [sys.executable, "-c", FLEET],
                           [sys.executable, "-c", APP + f"raise SystemExit({exit_code})"], Event())
    finally:
        os.umask(old)
    assert result == exit_code and snapshots == ["start", "end"]
    assert (args.job / "ran").exists() and (args.job / "stop-fleet").exists()
    assert not (args.job / "fleet/api-key").exists()
    attempt = args.job / "phases/shards/attempt1"
    assert int((attempt / "launcher_exit_code").read_text()) == exit_code
    assert float((attempt / "started_at").read_text()) < float((attempt / "ended_at").read_text())


def test_sampler_recovers_a_torn_final_row(tmp_path):
    log = tmp_path / "resources.jsonl"
    log.write_bytes(b'{"event":"start"}\n{"t":')
    with log.open("a+b") as stream:
        sample.recover_last_line(stream, log)
    assert log.read_bytes() == b'{"event":"start"}\n'
    assert next(tmp_path.glob("*.partial")).read_bytes() == b'{"t":'


def test_transport_comparison_distinguishes_writes_with_identical_versions():
    from runtime_info import reviewed_copy

    method = """class PayloadBytesIO(StructIO):
    def write(self, writer, payload):
        super().write(writer, len(payload))
        writer.write(bytes(payload.data))
"""
    assert reviewed_copy(method)
    assert not reviewed_copy(method.replace("bytes(payload.data)", "payload.data"))
    assert not reviewed_copy(method.replace("write(self", "other(self"))
