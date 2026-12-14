"""A returned PR3 campaign can be successful, fail, or have an indeterminate terminal row."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from outcomes import campaign_outcomes

with TemporaryDirectory() as tmp:
    root = Path(tmp)
    args = (root,root/"cache")
    r = {"counts":{"agents_requested":6,"agents":3,"agents_failed":2},"knobs":{"agents":{"first":0}}}
    f = root/"agents.jsonl"
    rows = [{"agent_id":"a0","n_sims":32,"best":{"is_good":False}},
            {"agent_id":"a2","error":"SimulationFailed: TaskCancelled: AsyncFlow cancelled the task"},
            {"agent_id":"a4","error":"RuntimeError: bad model response"}]
    f.write_text("".join(json.dumps(row)+"\n" for row in rows))
    audit = campaign_outcomes(r,*args)
    assert audit["consistent"] and audit["successful"]==1 and audit["failed"]==2 and audit["returned"]==3
    assert audit["unreturned"]==3 and audit["failed_mentioning_cancellation"]==1
    assert audit == campaign_outcomes(r,*args)
    rows.extend([None,{"agent_id":"a3","error":None},{"agent_id":"a5","status":"cancelled"}])
    r["counts"]["agents"] = 6
    f.write_text("".join(json.dumps(row)+"\n" for row in rows))
    audit = campaign_outcomes(r,*args)
    assert not audit["consistent"] and not audit["row_evidence_complete"] and audit["successful"]==1
    assert (audit["null_rows"],audit["null_error_rows"],audit["explicit_cancellation_without_error"],audit["other_returned"])==(1,1,1,3)
