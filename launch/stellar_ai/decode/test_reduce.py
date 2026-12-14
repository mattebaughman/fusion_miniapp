import json
from pathlib import Path
import tempfile
import unittest
from reduce import Clock, NS, engine_changes, make_summary, sweep

class MeasurementTests(unittest.TestCase):
    def test_nonoverlapping_local_peaks_never_sum(self):
        iv={'A':[(1,3,10),(3,4,1)],'B':[(3,5,12),(3,4,4)],'C':[(2,3,4)]}
        summary,curve=sweep(iv,(0,6))
        self.assertEqual(summary['peak'],14)
        self.assertEqual(summary['peak_contributing_engines'],2)
        self.assertAlmostEqual(summary['mean_decode'],49/6)

    def test_clock_corrected_overlap(self):
        start=10*NS
        with tempfile.TemporaryDirectory() as tmp:
            job=Path(tmp); phase=job/'phase'; phase.mkdir(); (job/'clocks').mkdir()
            plan=dict(branch='dev',hosts=['a','b'],start_epoch_s=10,end_epoch_s=12)
            (phase/'plan.json').write_text(json.dumps(plan))
            for h,off,n in [('a',0,50),('b',2000000,100)]:
                node=job/'nodes'/h/'decode'; node.mkdir(parents=True)
                clock=dict(boot_id='abc',host_epoch_ns=start+off+NS//2,
                           offset_lo_ns=off-10000,offset_hi_ns=off+10000,rtt_ns=30000)
                (job/'clocks'/f'{h}.jsonl').write_text(json.dumps(clock)+'\n')
                meta=dict(event='open',host=h,gpu='0',boot_id='abc',pp=1,tp=1,spec=False,ubatching=False)
                step=dict(event='step',i=1,s0=start+off+100_000_000,s1=start+off+110_000_000,
                          e0=start+off+250_000_000,e1=start+off+260_000_000, c=[n,n,0,n,0,n],
                          ntp_ns=None,ntp_t=start,gpu_ms=150.,forward_error=None)
                (node/'batch-0-50.jsonl').write_text(json.dumps(meta)+'\n'+json.dumps(step)+'\n')
            summary=make_summary(phase,job,phase/'curve.csv')
            self.assertEqual(summary['strict_peak_concurrent_decode'],150)
            self.assertEqual(summary['engines_observed'],2)
            self.assertEqual(summary['peak_contributing_engines'],2)
            self.assertGreater(summary['strict_s_ge_90pct_peak'],.13)
            self.assertFalse(summary['full_fleet_seen'])
            plan["gpus_per_node"]=1
            (phase/'plan.json').write_text(json.dumps(plan))
            self.assertTrue(make_summary(phase,job)['full_fleet_seen'])
            (job/'clocks'/'a.jsonl').unlink()
            (job/'clocks'/'b.jsonl').unlink()
            self.assertIsNone(make_summary(phase,job)['strict_peak_concurrent_decode'])
if __name__=='__main__':
    unittest.main()
