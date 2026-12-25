"""Time to build merged packs once per rollout (Qwen3-0.6B shapes): fp32 sum base + B @ A, rounding, oneDNN / FBGEMM pack."""
import argparse, json, os, platform, statistics, subprocess, sys, time
p = argparse.ArgumentParser(); p.add_argument("--out", default = "x.json"); p.add_argument("--deps", default = ""); p.add_argument("--tiny", action = "store_true"); a = p.parse_args()
import torch
def _pack(weight, dtype, rows):
    return torch.ops.mkldnn._reorder_linear_weight(weight.detach().to(dtype).contiguous(), rows)


S = [(1024, 2048), (1024, 1024), (1024, 1024), (2048, 1024), (1024, 3072), (1024, 3072), (3072, 1024)]  # in, out
W = [torch.randn(o, i).mul_(0.02).bfloat16() for _ in range(28) for i, o in S]; A = [torch.randn(16, w.shape[1]) for w in W]; B = [torch.randn(w.shape[0], 16) * 1e-4 for w in W]
r = {"threads": torch.get_num_threads(), "cap": torch.backends.cpu.get_cpu_capability(), "machine": platform.machine(), "weights_m": sum(w.numel() for w in W) / 1e6}
def t(f):
    x = []
    for _ in range(5): s = time.perf_counter(); f(); x.append(time.perf_counter() - s)
    return round(statistics.median(x), 3)
def merged(dt):
    for w, x, y in zip(W, A, B): torch.addmm(w.float(), y, x).to(dt)
def packed(dt, merge):
    for w, x, y in zip(W, A, B):
        v = (torch.addmm(w.float(), y, x) if merge else w).to(dt); _pack(v, dt, 4)
def fbgemm():
    for w, x, y in zip(W, A, B): torch.ops.quantized.linear_prepack_fp16(torch.addmm(w.float(), y, x), None)
for n, f in {"merge fp32": lambda: merged(torch.float32), "merge to bf16": lambda: merged(torch.bfloat16), "pack bf16": lambda: packed(torch.bfloat16, False), "merge + pack bf16": lambda: packed(torch.bfloat16, True),
             "merge + pack fp32": lambda: packed(torch.float32, True), "merge + fbgemm fp16": fbgemm}.items():
    try: r[n] = t(f)
    except Exception as e: r[n] = str(e)[:150]
print(r); json.dump({"job": "cput_packt", "passed": True, **r}, open(a.out, "w"))
