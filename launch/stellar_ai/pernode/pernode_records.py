"""Classify original host records independently of campaign success and merge eligibility."""
import collections
import json
from pathlib import Path
import time

REQUESTED = ("signal", "stop file", "phase time limit")
VERIFIER_STOPS = ("phase time limit", "stop file")


def _load(p):
    try:
        data = json.loads(Path(p).read_text())
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def host_row(run: Path, h: str) -> tuple[dict, dict | None]:
    d, row = run / "out" / h, {}
    st = _load(d / "status.json") or {}
    failed = _load(d / "failed.json")
    if isinstance(failed, dict):
        row["failed"] = failed.get("error")
    rec = _load(d / "run/run_record.json")
    complete = rec is not None and isinstance(rec.get("autonmi"), dict) and bool(rec["autonmi"])
    if rec is None:
        rec = _load(d / "run/run_record.partial.json")
        row["checkpoint"] = rec is not None
    kind = "complete" if complete else "partial" if rec is not None else "none"
    crash, stop_e, crash_e = bool(st.get("console_crash_seen")), st.get("stop_epoch_s"), st.get("crash_epoch_s")
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
    crash_after_stop = crash and num(stop_e) and num(crash_e) and stop_e <= crash_e
    row.update(record_status=rec.get("status") if rec else None, record_kind=kind, exit_code=st.get("exit_code"),
               stop_reason=st.get("stop_reason"), teardown_hang=st.get("teardown_hang", False),
               head_pid_at=st.get("head_pid_at"), record_at=st.get("record_at"), start_epoch_s=st.get("start_epoch_s"),
               end_epoch_s=st.get("end_epoch_s"), shm_entries_before=st.get("shm_entries_before"),
               shm_entries_after=st.get("shm_entries_after"), leftover_processes=st.get("leftover_processes"),
               console_crash_seen=crash, crash_epoch_s=crash_e, stop_epoch_s=stop_e,
               crash_after_stop_s=round(crash_e - stop_e, 3) if crash_after_stop else None)
    if rec:
        row["wall_seconds"] = rec.get("wall_seconds")
        row["counts"] = rec["counts"] if isinstance(rec.get("counts"), dict) else {}
    # A requested interruption is a recorded harness outcome, even if model work failed.
    row["ok"] = row["record_status"] == "pass" or (row["record_status"] == "interrupted"
                                                  and row["stop_reason"] in REQUESTED)
    row["verifier_path"] = ("missing" if kind == "none" else "limited (partial interrupted record)"
                            if kind == "partial" and row["record_status"] == "interrupted"
                            and row["stop_reason"] in VERIFIER_STOPS else
                            "rejected (unplanned interruption)" if kind == "partial" and row["record_status"] == "interrupted"
                            else kind)
    if crash and not crash_after_stop:
        row["note"] = "Dragon crash before stop or without a known stop time"
    if not row["ok"]:
        row["not_ok_because"] = ("no readable record" if kind == "none" else
                                 f"status {row['record_status']}, stop {row['stop_reason']}")
    return row, rec


def summarize(run: Path, hosts: list[str], stop_t=None, stop_kind=None, merge=None) -> dict:
    per, totals = {}, {}
    for h in hosts:
        row, rec = host_row(run, h)
        for k, v in (row.get("counts") or {}).items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                totals[k] = totals.get(k, 0) + v
        per[h] = row
    kinds = collections.Counter(r["record_kind"] for r in per.values())
    crashes = [r["crash_after_stop_s"] for r in per.values() if r["crash_after_stop_s"] is not None]
    clean = all(r["record_kind"] == "complete" and r["record_status"] == "pass"
                and r["exit_code"] == 0 and not r["console_crash_seen"] and not r["teardown_hang"]
                and r.get("counts", {}).get("agents_failed") == 0 for r in per.values())
    return dict(layout="pernode", all_passed=bool(per) and clean, t=time.time(), nodes=len(hosts),
                records=sum(r["record_status"] is not None for r in per.values()),
                records_complete=kinds.get("complete", 0), records_partial=kinds.get("partial", 0),
                records_limited=sum(r["verifier_path"].startswith("limited") for r in per.values()),
                records_clean=sum(r["record_kind"] != "none" and type((r.get("counts") or {}).get("agents_failed")) is int
                                  and (r.get("counts") or {}).get("agents_failed") == 0 for r in per.values()),
                hosts_without_record=sorted(h for h, r in per.items() if r["record_kind"] == "none"),
                crash_not_after_stop=sorted(h for h, r in per.items() if "note" in r),
                ok=all(r["ok"] for r in per.values()) and bool(per),
                stop_epoch_s=stop_t or None, stop_kind=stop_kind or None,
                totals=totals, totals_note="sums over every record, partial ones included" if kinds.get("partial") else None,
                dragon_crash_after_stop={"hosts": len(crashes), "seconds_min": min(crashes, default=None),
                                         "seconds_max": max(crashes, default=None)},
                per_node=per,
                record_status=dict(collections.Counter(str(r["record_status"] or "none") for r in per.values())),
                record_kinds=dict(kinds), merge=merge or None)


def merge_inputs(run, plan):
    """Never merge a subset or promote a temporary checkpoint to a final record."""
    folders = []
    for host in plan["hosts"]:
        row, rec = host_row(run, host)
        if row["record_kind"] != "complete":
            raise ValueError(f"{host}: {row['record_kind']} record")
        actual = rec.get("knobs", {}).get("agents", {})
        expected = plan["per_node"][host]
        if actual.get("first", 0) != expected["first"] or actual.get("count") != expected["count"]:
            raise ValueError(f"{host}: campaign range differs from plan")
        if rec.get("run", {}).get("host", "").split(".")[0] != host:
            raise ValueError(f"{host}: record belongs to a different host")
        folders.append(run / "out" / host / "run")
    return folders
