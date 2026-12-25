"""Decode matmuls of a whole small model (weights streamed from RAM): torch.mm against oneDNN / FBGEMM packed weights."""
import argparse, json, os, sys, time
p = argparse.ArgumentParser(); p.add_argument("--out", required=True); p.add_argument("--tiny", action="store_true"); p.add_argument("--layers", type=int, default=12); p.add_argument("--sec", type=float, default=2.0)
a = p.parse_args(); a.out = os.path.abspath(a.out); sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cput_bench import cpu_info
import torch
R = {"job": "cput_dec", "passed": True, "cpu": cpu_info(), "torch": torch.__version__, "rows": []}; print("CPU", json.dumps(R["cpu"]), flush=True)
phys = max(1, os.cpu_count() // 2) if R["cpu"].get("machine") not in ("aarch64", "arm64") else os.cpu_count()
if os.environ.get("CPUT_PHYS"): phys = int(os.environ["CPUT_PHYS"])
torch.set_num_threads(phys); torch.manual_seed(0)
SH = [(2048, 1024), (1024, 1024), (1024, 1024), (1024, 2048), (3072, 1024), (3072, 1024), (1024, 3072)]   # (out, in) of one Qwen3-0.6B layer
W32 = [torch.randn(*s) * 0.02 for _ in range(a.layers) for s in SH]; n = sum(w.numel() for w in W32)
lp = torch.ops.mkldnn._linear_pointwise; reorder = torch.ops.mkldnn._reorder_linear_weight
def run(name, dt, M, fn, ws):
    xs = {k: torch.randn(M, k).to(dt) for k in (1024, 2048, 3072)}
    try:
        def go():
            for w, (o, i) in ws: y = fn(xs[i], w)
            return y
        go(); best, s = 1e9, time.perf_counter()
        while time.perf_counter() - s < a.sec: t = time.perf_counter(); go(); best = min(best, time.perf_counter() - t)
        R["rows"].append(dict(what=name, dtype=str(dt)[6:], M=M, ms=round(best * 1e3, 2), gflops=round(2 * M * n / best / 1e9, 1)))
    except Exception as e: R["rows"].append(dict(what=name, dtype=str(dt)[6:], M=M, err=repr(e)[:200]))
    print(json.dumps(R["rows"][-1]), flush=True); json.dump(R, open(a.out, "w"))
sh = SH * a.layers
with torch.inference_mode():
    for dt in (torch.bfloat16, torch.float32):
        W = [w.to(dt) for w in W32]; plain = list(zip(W, sh))
        for M in (1, 4, 8, 16, 64):
            run("F.linear", dt, M, lambda x, w: torch.nn.functional.linear(x, w), plain)
            run("onednn plain weight", dt, M, lambda x, w: lp(x, w, None, "none", [], ""), plain)
            for hint in {M, 1} if M == 4 else {M}:
                try: t = time.perf_counter(); pk = [(reorder(w, hint), s) for w, s in plain]; t = time.perf_counter() - t
                except Exception as e: R["rows"].append(dict(what="reorder", err=repr(e)[:200])); print(R["rows"][-1]); continue
                run(f"onednn packed, hint {'M' if hint == M else 1} (pack {t:.2f} s)", dt, M, lambda x, w: lp(x, w, None, "none", [], ""), pk); del pk
    eng = next((e for e in ("x86", "fbgemm") if e in torch.backends.quantized.supported_engines), None)
    if eng:
        torch.backends.quantized.engine = eng
        try:
            pk = [(torch.ops.quantized.linear_prepack_fp16(w, None), s) for w, s in zip(W32, sh)]
            for M in (1, 4, 8, 16, 64): run("fbgemm fp16 packed", torch.float32, M, lambda x, w: torch.ops.quantized.linear_dynamic_fp16(x, w), pk)
        except Exception as e: print("fp16 pack", repr(e)[:200])
    x = torch.randn(4, 1024).bfloat16(); w = W32[0].bfloat16(); y0, y1 = torch.nn.functional.linear(x, w), lp(x, reorder(w, 4), None, "none", [], "")
    ref = (x.double() @ w.double().t()); R["err"] = [float((y.double() - ref).norm() / ref.norm()) for y in (y0, y1)] + [bool(torch.equal(y0, y1))]; print("err", R["err"])
json.dump(R, open(a.out, "w"))
