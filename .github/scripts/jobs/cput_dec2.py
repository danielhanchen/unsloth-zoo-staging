"""Second part: fp16 / bf16 weights without packing, and what making and undoing 16-bit copies costs: time of one pass over N layers of Qwen3-1.7B sized projections."""
import unsloth, os, time, statistics, torch, torch.nn.functional as F
torch.manual_seed(0); torch.set_grad_enabled(False)
SH = [(2048, 6144), (2048, 6144), (6144, 2048), (2048, 2048), (2048, 1024), (2048, 1024), (2048, 2048)]
L = int(os.environ.get("LAYERS", "8")); logical = os.cpu_count()
W = [torch.randn(o, i) * 0.02 for _ in range(L) for i, o in SH]
R["micro"] = []; R["cap"] = torch.backends.cpu.get_cpu_capability(); R["torch"] = torch.__version__; R["threads0"] = torch.get_num_threads()
from unsloth_zoo.cpu import fp16_decode as f16, onednn_decode as od, runtime
R["bf16"] = runtime.cpu_bf16_supported(); R["rollout_threads"] = runtime.rollout_threads(); R["fbgemm"] = f16.fp16_decode_available()
def run(name, build, mul, rows, dt):
    try:
        t = time.perf_counter(); P = build(); b = time.perf_counter() - t
        X = [torch.randn(rows, w.shape[1], dtype=dt) for w in W[:len(SH)]]
        ts = []
        for _ in range(int(os.environ.get("REPS", "7"))):
            t = time.perf_counter()
            for k, p in enumerate(P): mul(X[k % len(SH)], p)
            ts.append(time.perf_counter() - t)
        y = mul(X[0], P[0]).double(); w = F.linear(X[0].double(), W[0].double())
        R["micro"].append(dict(what=name, rows=rows, thr=torch.get_num_threads(), ms=round(1e3 * statistics.median(ts), 1), build_s=round(b, 2), err=float((y - w).norm() / w.norm())))
    except Exception as e: R["micro"].append(dict(what=name, rows=rows, err=repr(e)[:200]))
def fb():
    from concurrent.futures import ThreadPoolExecutor
    with f16._quantized_engine(f16._fbgemm_engine()), ThreadPoolExecutor(torch.get_num_threads()) as p: return list(p.map(lambda w: torch.ops.quantized.linear_prepack_fp16(w, None), W))
H = [w.half() for w in W]; B = [w.bfloat16() for w in W]
def best(f):
    ts = []
    for _ in range(4):
        t = time.perf_counter(); f(); ts.append(time.perf_counter() - t)
    return round(1e3 * min(ts), 1)
buf = [torch.empty_like(w) for w in W]
for thr in sorted({torch.get_num_threads(), R["rollout_threads"] or logical}):
    torch.set_num_threads(thr)
    for rows in (1, 2, 4):
        run("fp32 dense", lambda: W, lambda x, w: F.linear(x, w), rows, torch.float32)
        run("fp16 dense, x fp16", lambda: H, lambda x, w: F.linear(x.half(), w).float(), rows, torch.float32)
        run("fp16 dense row by row", lambda: H, lambda x, w: torch.stack([torch.mv(w, r) for r in x.half()]).float(), rows, torch.float32)
        run("bf16 dense, x bf16", lambda: B, lambda x, w: F.linear(x.bfloat16(), w).float(), rows, torch.float32)
        if R["fbgemm"] and thr == torch.get_num_threads(): run("fp16 fbgemm", fb, lambda x, w: torch.ops.quantized.linear_dynamic_fp16(x, w), rows, torch.float32)
    for n, f in (("fp32 -> fp16", lambda: [h.copy_(w) for h, w in zip(H, W)]), ("fp16 -> fp32 into a buffer", lambda: [b.copy_(h) for b, h in zip(buf, H)]), ("bf16 -> fp32 into a buffer", lambda: [b.copy_(h) for b, h in zip(buf, B)]), ("fp16 -> fp32 new", lambda: [h.float() for h in H])):
        R["micro"].append(dict(what=n, rows=0, thr=thr, ms=best(f), err=0.0))
    try:
        from unsloth.kernels.gguf_reference import dequantize_gguf
        import numpy as np, gguf
        from gguf import GGMLQuantizationType as G
        q = torch.randint(0, 256, (W[0].shape[0], W[0].shape[1] // 256 * 144), dtype=torch.uint8)
        t = []
        for _ in range(6):
            s0 = time.perf_counter(); y = dequantize_gguf(q, int(G.Q4_K), tuple(W[0].shape), torch.float32, fast_cpu=True); t.append(time.perf_counter() - s0)
        R["micro"].append(dict(what="GGUF Q4_K decode, all layers (from one)", rows=0, thr=thr, ms=round(1e3 * min(t) * sum(w.numel() for w in W) / W[0].numel(), 1), err=0.0))
    except Exception as e: R["micro"].append(dict(what="gguf decode", rows=0, thr=thr, err=repr(e)[:300]))
