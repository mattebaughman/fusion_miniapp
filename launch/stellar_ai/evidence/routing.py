"""Run the phase-local physical routing verifier and retain attribution evidence outside raw runs."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

TOOL = Path(__file__).resolve().parent.parent / "global_runtime/routes.py"


def verify_run(src, urls, destination):
    config = src/"campaign.json"
    if not config.is_file():
        return None
    try:
        settings = json.loads(config.read_text())
        if settings["config"]["runtime"] != "dragon" or settings["knobs"]["llm"]["mode"] != "openai":
            return None
        if not TOOL.is_file():
            return {"status":"unavailable", "reason":"routing verifier missing"}
        h = hashlib.sha256((str(src) + str(urls) + str(TOOL.stat().st_mtime_ns)).encode())
        inputs = [config]
        for pattern in ("populations/*/population.json", "otel/*/metrics.jsonl", "otel/*/spans.jsonl"):
            inputs.extend(sorted(src.glob(pattern)))
        for path in inputs:
            st = path.stat()
            h.update(str((str(path), st.st_size, st.st_mtime_ns)).encode())
        folder = destination / "routing" / h.hexdigest()[:20]
        folder.mkdir(parents=True, exist_ok=True)
        manifest = folder/"physical-endpoints.txt"
        out = folder/"routes.json"
        if not out.exists():
            manifest.write_text("\n".join(urls)+"\n")
            budget = min(1200 if os.environ.get("FUSION_EVIDENCE_RECOVERY") else 360, int(float(os.environ.get("FUSION_EVIDENCE_REDUCE_UNTIL",time.time()+420))-time.time()))
            if budget < 10:
                return {"status":"deferred","reason":"CPU analysis clock near deadline"}
            stage = folder/f".routes.{os.getpid()}.json"
            with (folder/"routes.log").open("w") as log:
                proc = subprocess.run([sys.executable,str(TOOL),str(src),"--physical-endpoints",str(manifest),"--output",str(stage)],
                                      timeout=budget,stdout=log,stderr=subprocess.STDOUT)
            if proc.returncode not in (0,1) or not stage.is_file():
                return {"status":"unavailable","log":str(folder/"routes.log"),"exit_code":proc.returncode}
            stage.replace(out)
        payload = json.loads(out.read_text())
        status = "sampled routes consistent" if (payload["placement_complete"] and
                    payload["sample_counts"]["chat_spans_attributed"] > 0) else "partial attribution"
        if payload["consistency_errors"]:
            status = "inconsistent routing"
        return {"status":status, "path":str(out), **{k:v for k,v in payload.items() if k in
                ("populations_configured","populations_physically_attributed","placement_complete","sample_counts","consistency_errors")}}
    except subprocess.TimeoutExpired as e:
        return {"status":"deferred", "reason":str(e)}
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as e:
        return {"status":"unavailable","reason":str(e)}


def verify(attempt, urls, destination, node_shards=None):
    if node_shards is None:
        return verify_run(attempt/"out",urls,destination)
    reports = {}
    counts = Counter()
    configured = attributed = 0
    for shard in node_shards:
        host = shard["host"]
        report = verify_run(attempt/"out"/host/"run", shard["endpoints"], destination)
        reports[host] = report or {"status":"unavailable","reason":"no application Dragon campaign configuration"}
        report = reports[host]
        counts.update(report.get("sample_counts",{}))
        configured += report.get("populations_configured",0)
        attributed += report.get("populations_physically_attributed",0)
    statuses = {r.get("status") for r in reports.values()}
    status = "partial attribution"
    if "inconsistent routing" in statuses:
        status = "inconsistent routing"
    elif "deferred" in statuses:
        status = "deferred"
    elif statuses == {"sampled routes consistent"}:
        status = "sampled routes consistent"
    return {"status":status,"scope":"independent node-local Dragon runtimes", "node_reports":reports,
            "sample_counts":dict(counts),"populations_configured":configured,"populations_physically_attributed":attributed,
            "placement_complete":bool(reports) and all(r.get("placement_complete") for r in reports.values()),
            "reason":"one or more per-node route audits deferred" if "deferred" in statuses else None}
