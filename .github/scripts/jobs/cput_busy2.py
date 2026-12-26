"""Hook of cput_bench.py: the user's own work beside the packing in a pause, for gentler ways to pack. Prints real cores."""
import os, sys, time, json, threading, subprocess, statistics as S, torch
from unsloth_zoo.cpu import dense_decode as dd, runtime as rt
model.for_inference(); ids = tok("### Instruction:\nWhy is the sky blue?\n### Response:\n", return_tensors="pt"); torch.manual_seed(0)
n = 1500; x, y = torch.randn(n, n), torch.randn(n, n); big = torch.randn(40_000_000)
def python(): return sum(i * i % 7 for i in range(12_000_000))
def once(f, sec):
    t = time.perf_counter(); f(); return max(1, round(sec / (time.perf_counter() - t)))
km, kc = once(lambda: x @ y, 1.0), once(lambda: big * 1.5, 1.0)
def matmul():
    for _ in range(km): z = x @ y
def memory():
    for _ in range(kc): z = big * 1.5
try: cores = len({l.strip() for l in subprocess.check_output(["lscpu", "-p=CORE,SOCKET"], text=True).splitlines() if l[0] != "#"})
except Exception: cores = None
R["cores"] = dict(real=cores, logical=os.cpu_count(), torch=torch.get_num_threads(), seen=rt.cpu_compute_cores()); print("CORES", R["cores"], flush=True)
found = [(m, k) for m in model.modules() if (k := dd._kind(m)) is not None]; build = dd._build_fbgemm
def packing(threads, group, rest, stop, done):
    """threads: cores this thread and its helpers may use (0 = all); rest: sleep as a multiple of the work"""
    dd._lowest_priority()
    if threads and hasattr(os, "sched_setaffinity"):
        cpus = sorted(os.sched_getaffinity(0)); os.sched_setaffinity(threading.get_native_id(), cpus[-threads:])
    with torch.no_grad():
        for i in range(0, len(found), group):
            if stop.is_set(): return
            t = time.perf_counter(); build(found[i:i + group], 1, prepare=dd._lowest_priority); done[0] += group
            if rest: stop.wait(rest * (time.perf_counter() - t))
variants = {"off": None, "now": (0, max(1, torch.get_num_threads()), 0), "one": (1, 1, 0), "one_rest1": (1, 1, 1), "one_rest4": (1, 1, 4), "half": (max(1, (cores or 2) // 2), 2, 0), "minus2_rest1": (max(1, (cores or 3) - 2), 2, 1)}
T = {w.__name__: {v: [] for v in variants} for w in (python, matmul, memory)}; rate = {v: [] for v in variants}
model.generate(**{k: ids[k] for k in ("input_ids", "attention_mask")}, max_new_tokens=8, min_new_tokens=8, do_sample=False); dd.stop_packing()
for rep in range(6):
    for work in (python, matmul, memory):
        for v in (list(variants) if rep % 2 else list(variants)[::-1]):
            dd._KEPT.clear(); stop, done, th = threading.Event(), [0], None
            if variants[v]: th = threading.Thread(target=packing, args=(*variants[v], stop, done), daemon=True); th.start(); time.sleep(0.2)
            d0 = done[0]; t = time.perf_counter(); work(); s = time.perf_counter() - t; T[work.__name__][v].append(s)
            if th: rate[v].append((done[0] - d0) / s); stop.set(); th.join()
R["busy_sum"] = {w: {v: round(S.median(q) / S.median(d["off"]), 3) for v, q in d.items()} for w, d in T.items()}
R["spread_off"] = {w: [round(min(d["off"]), 3), round(max(d["off"]), 3)] for w, d in T.items()}
R["layers_per_s"] = {v: round(S.median(q), 1) for v, q in rate.items() if q}; R["layers"] = len(found); R["answers"] = []; R["ans_s"] = R["busy_sum"]; R["peak_rss_gb"] = rss()
json.dump(R, open(a.out, "w"), default=str); print("BUSY", json.dumps({k: R[k] for k in ("cores", "busy_sum", "spread_off", "layers_per_s", "layers")}), flush=True); os._exit(0)
