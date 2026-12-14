"""Count returned, successful, failed and unreturned campaigns from original application rows."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

CANCEL = re.compile(r"\b(?:taskcancell?ed|cancell?ederror|cancell?ed|cancellation)\b",re.I)
FIELDS = ("returned","successful","failed","other_returned","failed_mentioning_cancellation","explicit_cancellation_without_error","null_rows","null_error_rows")


def campaign_outcomes(record, folder, cache):
    counts = record.get("counts") or {}
    requested, returned, failed = (counts.get(k) for k in ("agents_requested","agents","agents_failed"))
    valid = (all(type(v) is int and v >= 0 for v in (requested,returned,failed)) and failed <= returned <= requested)
    counters = {"requested":requested,"returned":returned,"failed":failed,"successful":returned-failed if valid else None}
    path = folder/"agents.jsonl"
    if record.get("merged_from") or not path.is_file():
        return {"source":"merged counters" if record.get("merged_from") else "run record counters only","counters":counters,
                "requested":requested, "returned":returned if valid else None,"failed":failed if valid else None,
                "successful":returned-failed if valid else None,"unreturned":requested-returned if valid else None,
                "row_evidence_complete":False,"consistent":None,"failed_mentioning_cancellation":None,
                "other_returned":None}
    st = path.stat()
    first = ((record.get("knobs") or {}).get("agents") or {}).get("first",0)
    fingerprint = f"v2|{path}|{st.st_ino}|{st.st_size}|{st.st_mtime_ns}|{first}|{counters}"
    cache.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(fingerprint.encode()).hexdigest()
    saved = cache/(key+".json")
    if saved.is_file():
        return json.loads(saved.read_text())
    seen = set()
    data = Counter()
    with path.open("rb") as stream:
        for line in stream:
            if not line.strip():
                continue
            data["returned"] += 1
            try:
                row = json.loads(line)
            except ValueError:
                data["malformed"] += 1
                data["other_returned"] += 1
                continue
            if not isinstance(row,dict):
                data["null_rows" if row is None else "malformed"] += 1
                data["other_returned"] += 1
                continue
            campaign = row.get("agent_id")
            if not isinstance(campaign,str) or not re.fullmatch(r"a(?:0|[1-9]\d*)",campaign):
                data["invalid_id"] += 1
            else:
                index = int(campaign[1:])
                if (type(requested) is int and type(first) is int and not first<=index<first+requested) or index in seen:
                    data["invalid_id"] += 1
                seen.add(index)
            err = row.get("error")
            status = row.get("status")
            if "error" in row:
                if isinstance(err,str) and err.strip():
                    data["failed"] += 1
                    if CANCEL.search(err) or (isinstance(status,str) and CANCEL.search(status)):
                        data["failed_mentioning_cancellation"] += 1
                else:
                    data["other_returned"] += 1
                    if err is None:
                        data["null_error_rows"] += 1
            elif isinstance(status,str) and CANCEL.search(status):
                data["other_returned"] += 1
                data["explicit_cancellation_without_error"] += 1
            elif ((status is None or status in ("pass","completed","success","succeeded")) and
                  type(row.get("n_sims")) is int and row["n_sims"]>=0 and isinstance(row.get("best"),dict)):
                data["successful"] += 1
            else:
                data["other_returned"] += 1
    result = {field:data[field] for field in FIELDS}
    result.update(source=str(path),counters=counters,requested=requested,unreturned=(requested-data["returned"] if
                  type(requested) is int and requested>=data["returned"] else None),invalid_ids=data["invalid_id"],
                  malformed_lines=data["malformed"],source_file_present=True,
                  row_evidence_complete=bool(valid and data["returned"]==returned and not data["invalid_id"] and not data["malformed"] and not data["other_returned"]),
                  consistent=bool(valid and not data["invalid_id"] and not data["malformed"] and not data["other_returned"]
                                  and data["returned"]==returned and data["failed"]==failed and data["successful"]==returned-failed))
    # Multiple CPU reductions may inspect the same immutable source concurrently.
    import os
    tmp = saved.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(result)+"\n")
    tmp.replace(saved)
    return result
