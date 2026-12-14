"""Host-observed bounds on actual GPU forwards containing post-prompt decode lanes.

Each completed forward has two CUDA events on the model runner's current stream.
CPU time before recording is a lower bound on its event. A background observer
timestamps the first confirmed completion and the last not-ready end query.
Observers never synchronize the submission thread. Only launches with real
scheduler state participate, so profiling and CUDA graph warmup are excluded.
"""
import ctypes
import functools
import json
import os
from pathlib import Path
import queue
import socket
import threading
import time

class Timex(ctypes.Structure):
    # Linux native struct timex through .status, with room for the remaining fields.
    _fields_ = [("modes", ctypes.c_uint), ("offset", ctypes.c_long),
                ("freq", ctypes.c_long), ("maxerror", ctypes.c_long),
                ("esterror", ctypes.c_long), ("status", ctypes.c_int),
                ("rest", ctypes.c_byte * 512)]

def ntp_bound():
    t = Timex()
    code = ctypes.CDLL(None, use_errno=True).adjtimex(ctypes.byref(t))
    if code < 0 or code == 5 or t.status & 0x40 or t.maxerror < 0:
        return None
    return int(t.maxerror) * 1000

def classify(np, computed, prompt, scheduled, discard):
    """One post-prompt input token per request. Prefill tail and padding excluded."""
    post = computed >= prompt
    strict = post & (scheduled == 1) & ~discard
    prefill_tokens = np.minimum(np.maximum(prompt - computed, 0), scheduled)
    return (int(strict.sum()), int(post.sum()), int((~post).sum()),
            int(scheduled.sum()), int(prefill_tokens.sum()),
            int((scheduled - prefill_tokens).sum()))

class Observation:
    def __init__(self, begin, end, counts, ordinal):
        self.begin = begin
        self.end = end
        self.counts = counts
        self.ordinal = ordinal
        self.submitted = threading.Event()
        self.error = None

class Recorder:
    def __init__(self, torch, runner):
        self.torch = torch
        self.trace_dir = Path(os.environ["FUSION_DECODE_DIR"])
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        self.gpu = os.environ["FUSION_DECODE_GPU"]
        self.ordinal = 0
        self.q = queue.SimpleQueue()
        self.device = torch.cuda.current_device()
        self.path = self.trace_dir / f"batch-{self.gpu}-{os.getpid()}.jsonl"
        self.stream = self.path.open("x", buffering=1)
        self.emit(dict(event="open", host=socket.gethostname().split(".")[0], gpu=self.gpu,
                       pid=os.getpid(), utc_ns=time.time_ns(), schema=1,
                       boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                       spec=runner.speculative_config is not None,
                       pp=runner.parallel_config.pipeline_parallel_size,
                       tp=runner.parallel_config.tensor_parallel_size,
                       ubatching=runner.parallel_config.use_ubatching,
                       device=str(torch.cuda.get_device_name(self.device)),
                       cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                       stream="GPUModelRunner._model_forward", clock="CLOCK_REALTIME",
                       fields="strict_decode, post_prompt_sequences, prefilling_sequences, input_tokens, prompt_input_tokens, post_prompt_input_tokens"))
        self.thread = threading.Thread(target=self.observe, daemon=True, name="fusion-cuda-event-observer")
        self.thread.start()

    def emit(self, row):
        self.stream.write(json.dumps(row, separators=(",", ":")) + "\n")

    def begin_step(self, counts):
        self.ordinal += 1
        pair = Observation(self.torch.cuda.Event(enable_timing=True),
                           self.torch.cuda.Event(enable_timing=True), counts, self.ordinal)
        pair.mono0 = time.monotonic_ns()
        pair.begin_lo = time.time_ns()
        pair.begin.record()
        self.q.put(pair)
        return pair

    def end_step(self, pair, error):
        pair.error = error
        try:
            pair.end_lo = time.time_ns()
            pair.end.record()
        finally:
            pair.submitted.set()

    def observe(self):
        self.torch.cuda.set_device(self.device)
        next_ntp = 0
        offset_sample = None
        while True:
            pair = self.q.get()
            try:
                # Nonblocking polling keeps synchronous CUDA waits off the forward path.
                while not pair.begin.query():
                    time.sleep(.001)
                begin_hi = time.time_ns()
                pair.submitted.wait()
                end_lo = pair.end_lo
                while True:
                    before = time.time_ns()
                    if pair.end.query():
                        break
                    end_lo = max(end_lo, before)
                    time.sleep(.001)
                end_hi = time.time_ns()
                if end_hi >= next_ntp:
                    offset_sample = ntp_bound()
                    ntp_at = time.time_ns()
                    next_ntp = end_hi + 1_000_000_000
                self.emit(dict(event="step", i=pair.ordinal, s0=pair.begin_lo, s1=begin_hi,
                               e0=end_lo, e1=end_hi, ntp_ns=offset_sample, ntp_t=ntp_at,
                               gpu_ms=pair.begin.elapsed_time(pair.end), c=pair.counts,
                               wall_monotonic_delta_ns=(end_hi-pair.begin_lo)-(time.monotonic_ns()-pair.mono0),
                               forward_error=pair.error))
            except Exception as exc:
                self.emit(dict(event="observer_error", i=pair.ordinal,
                               utc_ns=time.time_ns(), error=repr(exc)))

def install(module):
    cls = module.GPUModelRunner
    orig_prepare = cls._prepare_inputs
    orig_forward = cls._model_forward

    @functools.wraps(orig_prepare)
    def prepare(self, scheduler_output, num_scheduled_tokens):
        out = orig_prepare(self, scheduler_output, num_scheduled_tokens)
        n = self.input_batch.num_reqs
        self._fusion_counts = classify(module.np, self.input_batch.num_computed_tokens_cpu[:n],
                                       self.input_batch.num_prompt_tokens[:n], num_scheduled_tokens,
                                       self.discard_request_mask.np[:n])
        return out

    @functools.wraps(orig_forward)
    def forward(self, *args, **kwargs):
        counts = getattr(self, "_fusion_counts", None)
        if counts is None:
            return orig_forward(self, *args, **kwargs)
        self._fusion_counts = None
        rec = getattr(self, "_fusion_recorder", None)
        if rec is None:
            rec = self._fusion_recorder = Recorder(module.torch, self)
        pair = rec.begin_step(counts)
        try:
            output = orig_forward(self, *args, **kwargs)
        except BaseException as exc:
            rec.end_step(pair, type(exc).__name__)
            raise
        rec.end_step(pair, None)
        return output

    cls._prepare_inputs = prepare
    cls._model_forward = forward
