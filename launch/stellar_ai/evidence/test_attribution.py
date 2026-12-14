"""Exercise contamination and clock provenance without coupling to Slurm."""
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from attribution import clock_quality, separation

urls = ["http://a:8100", "http://b:8100"]
before = {"phase":"old","attempt":"attempt1","start":100,"end":115,"drain_rc":"1","drain_last":"",
          "drain_log":"prior/drain.log","outcome":"interrupted"}
current = {"phase":"new","attempt":"attempt1","start":120,"end":250,"outcome":"record"}
window = {"id":"new/attempt1","start":120, "end":250, "endpoints":urls, "metadata":{}}
with TemporaryDirectory() as tmp:
    root = Path(tmp)
    check = lambda: separation(root,window,[before,current])
    assert not check()["rank_eligible"]
    dst = root/"start.json.gz"
    window["start_snapshot"] = str(dst)
    def snapshot(t,gauges):
        with gzip.open(dst,"wt") as f:
            json.dump({"t":t,"t_end":t+.1,"metrics":gauges},f)
    idle = {u:'vllm:num_requests_running{engine="0"} 0\nvllm:num_requests_waiting{engine="0"} 0' for u in urls}
    snapshot(117,idle)
    assert check()["status"] == "zero gauges before launch"
    snapshot(122,idle)
    assert not check()["rank_eligible"]
    snapshot(117,{**idle,urls[1]:'vllm:num_requests_running{engine="0"} 0'})
    assert not check()["rank_eligible"]
    before.update(drain_rc="0",drain_last="drain: t+8s running=0 waiting=0 unreachable_or_missing_gauge=0")
    assert check()["status"] == "predecessor drained"
    snapshot(117,{**idle,urls[1]:idle[urls[1]].replace("} 0","} 1")})
    assert not check()["rank_eligible"]
    snapshot(122,idle)
    current["phase"] = "old"
    current["attempt"] = "attempt2"
    assert not check()["rank_eligible"]
clocks = {h:{"status":"Normal","root_distance_s":.01,"local_minus_ntp_s":.0001} for h in ("a","b")}
assert clock_quality(clocks,urls)["rank_eligible"]
clocks["a"]["local_minus_ntp_s"] = .6
assert not clock_quality(clocks,urls)["rank_eligible"]
clocks["a"]["local_minus_ntp_s"] = .0
clocks["b"]["health_local_clock_reversals"] = 1
assert not clock_quality(clocks,urls)["rank_eligible"]
assert not clock_quality({},urls)["rank_eligible"]
print("Predecessor drains, boundary idle evidence, retries, unsynchronized clocks and reversed elapsed intervals passed.")
samples = [{"status":"Normal","local_minus_ntp_s":0.001,"root_distance_s":.01,
            "capture_epoch":t,"finished_epoch":t+.01} for t in (10,310,610,910)]
clocks = {h:{"periodic":[dict(row) for row in samples]} for h in ("a","b")}
result = clock_quality(clocks, urls, 300, 612)
assert result["rank_eligible"] and result["per_host_coverage"]["a"]["scope"] == "bracketed by clock samples"
clocks["a"]["periodic"][2]["status"] = "Not synchronised"
assert not clock_quality(clocks, urls, 300, 612)["rank_eligible"]
clocks["a"]["periodic"] = clocks["a"]["periodic"][:1]
assert not clock_quality(clocks, urls, 300, 1000)["rank_eligible"]
print("Phase-bounding chrony samples, missed five-minute checks and transient sync loss passed.")
