"""Which kernel decodes one token fastest: time of one pass over N layers of Qwen3-1.7B sized projections."""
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
for thr in sorted({torch.get_num_threads(), R["rollout_threads"] or logical}):
    torch.set_num_threads(thr)
    for rows in eval(os.environ.get("ROWS", "(1, 2, 4, 8, 32, 128, 512)")):
        run("fp32 dense", lambda: W, lambda x, w: F.linear(x, w), rows, torch.float32)
        if rows <= 8: run("fp32 onednn pack", lambda: [od._pack(w, torch.float32, rows) for w in W], lambda x, w: od._multiply(x, w, None), rows, torch.float32)
        if R["fbgemm"]: run("fp16 fbgemm", fb, lambda x, w: torch.ops.quantized.linear_dynamic_fp16(x, w), rows, torch.float32)
        if R["bf16"]:
            run("bf16 dense", lambda: [w.bfloat16() for w in W], lambda x, w: F.linear(x, w), rows, torch.bfloat16)
            run("bf16 onednn pack", lambda: [od._pack(w, torch.bfloat16, rows) for w in W], lambda x, w: od._multiply(x, w, None), rows, torch.bfloat16)
            if R["fbgemm"]: run("fp16 fbgemm of bf16", fb, lambda x, w: torch.ops.quantized.linear_dynamic_fp16(x.float(), w).bfloat16(), rows, torch.bfloat16)
        elif rows <= 32: run("bf16 weights upcast", lambda: [w.bfloat16() for w in W], lambda x, w: F.linear(x, w.float()), rows, torch.float32)
