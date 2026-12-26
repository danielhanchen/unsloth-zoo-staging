"""Hook of cput_bench.py: the user's own work right after an answer, with and without packing in the pause."""
import os, sys, time, json, threading, psutil, torch
from unsloth_zoo.cpu import dense_decode as dd
model.for_inference(); ids = tok("### Instruction:\nWhy is the sky blue?\n### Response:\n", return_tensors="pt"); torch.manual_seed(0)
x, y = torch.randn(1500, 1500), torch.randn(1500, 1500); big = torch.randn(40_000_000)
def python(): return sum(i * i % 7 for i in range(12_000_000))
def matmul():
    for _ in range(14): z = x @ y
def memory():
    for _ in range(40): z = big * 1.5
def idle(): time.sleep(2.0)
def packing(): return any(t.name == "unsloth-pack-weights" for t in threading.enumerate())
rows = R["busy"] = []
for rep in range(4):
    for work in (python, matmul, memory, idle):
        for on in ((0, 1) if rep % 2 else (1, 0)):
            os.environ["UNSLOTH_CPU_PACK_IN_PAUSES"] = str(on); dd.stop_packing(); dd._KEPT.clear(); dd._ANSWERED.clear()
            with torch.no_grad(): model.generate(**{k: ids[k] for k in ("input_ids", "attention_mask")}, max_new_tokens=8, min_new_tokens=8, do_sample=False)
            time.sleep(0.6); a0 = packing(); k0 = len(dd._KEPT); t = time.perf_counter(); work(); s = time.perf_counter() - t; a1 = packing(); k1 = len(dd._KEPT)
            t = time.perf_counter(); dd.stop_packing(); rows.append(dict(work=work.__name__, on=on, s=round(s, 3), alive=[a0, a1], packed=[k0, k1], stop_s=round(time.perf_counter() - t, 3)))
import statistics as S
R["busy_sum"] = {w: {on: round(S.median(r["s"] for r in rows if r["work"] == w and r["on"] == on), 3) for on in (0, 1)} for w in ("python", "matmul", "memory", "idle")}
R["stop_max"] = max(r["stop_s"] for r in rows if r["on"]); R["peak_rss_gb"] = rss(); R["threads"] = torch.get_num_threads(); R["answers"] = []; R["ans_s"] = R["busy_sum"]
json.dump(R, open(a.out, "w"), default=str); print("busy", R["busy_sum"], R["stop_max"], flush=True); os._exit(0)
