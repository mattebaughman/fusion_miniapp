import json
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace as NS
import unittest

import numpy as np
from fusion_decode import classify, install

class FakeEvent:
    def __init__(self, enable_timing):
        self.t = None
    def record(self):
        self.t = time.monotonic()
    def query(self):
        return self.t is not None
    def elapsed_time(self, end):
        return 1000 * (end.t - self.t)

class Tests(unittest.TestCase):
    def test_classification(self):
        # prompt chunk, final one-token prefill, generated tokens, replay, multi-token
        count = classify(np, np.array([1,9,10,11,12,15]), np.array([10]*6),
                         np.array([2,1,1,1,1,3]), np.array([1,0,0,0,1,0], dtype=bool))
        self.assertEqual(count, (2,4,2,9,3,6))

    def test_real_paired_hook(self):
        class Runner:
            def _prepare_inputs(self, sched, lengths):
                self.discard_request_mask = NS(np=np.array([False,False]))
                return "prepared"
            def _model_forward(self):
                time.sleep(.005)
                return "result"
        cuda = NS(Event=FakeEvent, set_device=lambda d: None,
                  current_device=lambda:0, get_device_name=lambda d: "mock")
        mod = NS(GPUModelRunner=Runner, np=np, torch=NS(cuda=cuda))
        install(mod)
        r=Runner()
        r.speculative_config=None
        r.parallel_config=NS(pipeline_parallel_size=1,tensor_parallel_size=1,use_ubatching=False)
        r.input_batch=NS(num_reqs=2,num_computed_tokens_cpu=np.array([20,10]),num_prompt_tokens=np.array([20,11]))
        with tempfile.TemporaryDirectory() as path:
            os.environ.update(FUSION_DECODE_DIR=path, FUSION_DECODE_GPU="2")
            self.assertEqual(r._model_forward(), "result")  # profiling, no scheduler
            self.assertEqual(list(Path(path).glob("*")), [])
            self.assertEqual(r._prepare_inputs(None,np.array([1,1])), "prepared")
            self.assertEqual(r._model_forward(), "result")
            file=next(Path(path).glob("batch-*"))
            limit=time.monotonic()+3
            while time.monotonic()<limit and len(file.read_text().splitlines())<2:
                time.sleep(.01)
            meta, step = [json.loads(row) for row in file.read_text().splitlines()]
            self.assertEqual(meta["gpu"],"2")
            self.assertEqual(step["c"],[1,1,1,2,1,1])
            self.assertLessEqual(step['s0'],step['s1'])
            self.assertLess(step['s1'],step['e0'])
            self.assertLessEqual(step['e0'],step['e1'])
            self.assertGreater(step['gpu_ms'],0)
if __name__=="__main__":
    unittest.main()
