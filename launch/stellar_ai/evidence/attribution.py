"""Check run-to-run separation and the timing evidence behind cross-host one-second bins."""
import math
import re
from urllib.parse import urlsplit

from metrics import read_snapshot


def idle_boundary(path, endpoints, previous_end, current_start):
    if not path:
        return {}
    try:
        start, end, texts = read_snapshot(path)
        if start<previous_end or end>current_start or current_start-end>300:
            return {}
        active = []
        for url in endpoints:
            metrics = texts[url].splitlines()
            for key in ("num_requests_running","num_requests_waiting"):
                values = [float(line.rsplit(" ",1)[1]) for line in metrics
                          if line.startswith(f"vllm:{key}{{") or line.startswith(f"vllm:{key} ")]
                if not values or any(not math.isfinite(v) or v<0 for v in values):
                    return {}
                if any(v>0 for v in values):
                    active.append(url)
        return {"epoch":[start,end],"active_endpoints":sorted(set(active))}
    except (KeyError,ValueError,OSError,TypeError,EOFError):
        return {}


def phase_sequence(job):
    history = []
    phase_states = {}
    status = job / "phase-status.tsv"
    if status.is_file():
        for line in status.read_text().splitlines():
            parts = line.split("\t")
            if len(parts) >= 3:
                phase_states[parts[0]] = (parts[1], parts[2].removeprefix("drain_rc="))
    phases = sorted(path for path in (job / "phases").glob("*") if path.is_dir())
    for phase in phases or [job]:
        for attempt in sorted(phase.glob("attempt[0-9]*")):
            try:
                start = float((attempt / "started_at").read_text())
            except (ValueError, OSError):
                continue
            try:
                end = float((attempt / "ended_at").read_text())
            except (ValueError, OSError):
                end = None
            outcome, rc = phase_states.get(phase.name,(None,None))
            path = phase/"drain.log"
            last = ""
            if path.is_file():
                lines = path.read_text().splitlines()
                last = lines[-1] if lines else ""
            history.append({"phase":phase.name,"attempt":attempt.name,"start":start,"end":end,
                            "outcome":outcome,"drain_rc":rc,"drain_last":last,"drain_log":str(path)})
    return sorted(history,key=lambda row:row["start"])


def separation(job, window, history):
    meta = window.get("metadata", {})
    chosen = [i for i,h in enumerate(history) if h["phase"] == meta.get("phase") and h["attempt"] == meta.get("attempt")]
    if not chosen:
        chosen = [i for i,h in enumerate(history) if h["end"] is not None and h["start"] <= window["start"]
                  and window["end"] <= h["end"]]
    if len(chosen) != 1:
        return {"status":"unverified","reason":"window lacks a unique link to an application attempt","rank_eligible":False}
    index = chosen[0]
    current = history[index]
    info = {"phase":current["phase"],"attempt":current["attempt"],"outcome":current["outcome"]}
    boundary = idle_boundary(window.get("start_snapshot"),window["endpoints"],
                             (history[index-1]["end"] if index else 0) or 0,current["start"])
    if boundary:
        info["phase_start_idle_probe"] = boundary
    if index == 0:
        if boundary.get("active_endpoints"):
            return dict(info,status="active servers before first launch",rank_eligible=False,
                        reason="boundary gauges recorded existing requests on the fresh job fleet")
        return dict(info,status="fresh allocation fleet",rank_eligible=True)
    prev = history[index-1]
    info["predecessor"] = f"{prev['phase']}/{prev['attempt']}"
    info.update(previous_end_epoch=prev["end"], previous_drain_rc=prev["drain_rc"], previous_drain_final=prev["drain_last"],
                previous_drain_log=prev["drain_log"])
    if prev["end"] is None or prev["end"] > current["start"]:
        return dict(info,status="unverified",rank_eligible=False,reason="predecessor has no verified stop before this launch")
    if boundary.get("active_endpoints"):
        return dict(info,status="active servers before launch",rank_eligible=False,
                    reason="phase boundary snapshot recorded active requests after preceding attempt")
    different_phase = prev["phase"] != current["phase"]
    confirmed = re.fullmatch(r"drain: t\+\d+s running=0(?:\.0+)? waiting=0(?:\.0+)? unreachable_or_missing_gauge=0",
                             prev["drain_last"].strip())
    if different_phase and prev["drain_rc"] == "0" and confirmed:
        return dict(info,status="predecessor drained",rank_eligible=True)
    if boundary:
        return dict(info,status="zero gauges before launch",idle_capture_epoch=boundary["epoch"],rank_eligible=True)
    return dict(info,status="possible carryover",rank_eligible=False,
                reason="no verified idle fleet between consecutive attempts, so phase counts and peaks may include prior requests")


def clock_quality(clocks, endpoints, start=None, end=None):
    hosts = sorted({urlsplit(url).hostname for url in endpoints})
    warnings, missing = [], []
    bounds, offsets = [], []
    coverage = {}
    for host in hosts:
        record = clocks.get(host,{})
        periodic = record.get("periodic", [])
        samples = [record]
        scope = "inventory only"
        if periodic and start is not None and end is not None:
            before = [row for row in periodic if row["finished_epoch"] <= start]
            after = [row for row in periodic if row["capture_epoch"] >= end]
            during = [row for row in periodic if row["finished_epoch"] > start and row["capture_epoch"] < end]
            samples = ([max(before,key=lambda s:s["finished_epoch"])] if before else []) + during
            if after:
                samples.append(min(after,key=lambda s:s["capture_epoch"]))
            scope = "bracketed by clock samples" if before and after else "nearest available periodic samples"
            if not samples:
                samples = [record]
                scope = "inventory only"
        times = [r["capture_epoch"] for r in samples if isinstance(r.get("capture_epoch"),(int,float))]
        info = {"scope":scope,"samples":len(samples),"first_epoch":min(times,default=None),"last_epoch":max(times,default=None)}
        coverage[host] = info
        if start is not None and end is not None and times:
            info["nearest_start_age_s"] = min(abs(start-t) for t in times)
            info["nearest_end_age_s"] = min(abs(end-t) for t in times)
            in_window = sorted(t for t in times if start <= t <= end)
            boundaries = [start,*in_window,end]
            info["longest_gap_in_phase_s"] = max(b-a for a,b in zip(boundaries,boundaries[1:]))
            if len(hosts) > 1 and periodic and max(info["nearest_start_age_s"], info["nearest_end_age_s"],
                                                    info["longest_gap_in_phase_s"]) > 630:
                warnings.append(f"{host} has a gap over two expected five-minute clock samples")
        if record.get("health_local_clock_reversals",0) or any(
                r.get("finished_epoch", r.get("capture_epoch",0) or 0) < (r.get("capture_epoch") or 0) for r in samples):
            warnings.append(f"{host} has a reversed local elapsed interval")
        if periodic and record.get("unreadable_clock_rows"):
            warnings.append(f"{host} has unreadable periodic clock observations")
        if periodic and any(b["capture_epoch"] < a["capture_epoch"] for a,b in zip(periodic,periodic[1:])):
            warnings.append(f"{host} has nonmonotonic periodic wall timestamps")
        local_bounds = []
        for row in samples:
            if row.get("status") != "Normal" or not isinstance(row.get("local_minus_ntp_s"),(int,float)):
                missing.append(host)
                continue
            offset = row["local_minus_ntp_s"]
            offsets.append(offset)
            if row.get("root_distance_s") is not None:
                local_bounds.append(abs(offset)+row["root_distance_s"])
            else:
                missing.append(host)
        if local_bounds:
            bounds.append(max(local_bounds))
    spread = max(offsets)-min(offsets) if len(hosts)>1 and len(offsets)>1 else None
    uncertainty = sum(sorted(bounds,reverse=True)[:2]) if len(bounds)>=2 else None
    if spread is not None and spread>.5:
        warnings.append("chrony offset spread exceeds half a second")
    if uncertainty is not None and uncertainty>.5:
        warnings.append("pairwise nominal chrony uncertainty exceeds half a second")
    if len(hosts)>1 and missing:
        warnings.append(f"missing or unsynchronized chrony evidence for {len(set(missing))} hosts")
    scope = "single host" if len(hosts)==1 else (
        "synchronized at inventory capture" if all(r["scope"]=="inventory only" for r in coverage.values()) else "screened phase clock samples")
    return {"status":"limited" if warnings else scope,"rank_eligible":not warnings,"per_host_coverage":coverage,
            "warnings":warnings,"missing_or_unsynchronized":sorted(set(missing)),
            "spread_local_minus_ntp_s":spread,"largest_sum_two_nominal_host_error_estimates_s":uncertainty,"screen_threshold_s":0.5}
