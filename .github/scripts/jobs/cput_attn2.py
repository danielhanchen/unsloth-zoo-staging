"""Block attention against torch's kernels: block sizes, lengths, bf16 and fp32."""
import argparse, base64, json, os, sys, time, types
p = argparse.ArgumentParser(); p.add_argument("--out", required=True); p.add_argument("--sec", type=float, default=0.8); p.add_argument("--tiny", action="store_true"); p.add_argument("--avx2", action="store_true")
a = p.parse_args(); a.out = os.path.abspath(a.out); sys.stdout.reconfigure(encoding="utf-8", errors="replace"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cput_bench import cpu_info
if a.avx2 and "ATEN_CPU_CAPABILITY" not in os.environ:
    import subprocess
    os.environ.update(ATEN_CPU_CAPABILITY="avx2", MKL_ENABLE_INSTRUCTIONS="AVX2", ONEDNN_MAX_CPU_ISA="AVX2"); sys.exit(subprocess.call([sys.executable, *sys.argv]))
import torch, torch.nn.functional as F
from cput_attn2_src import SRC
M = types.ModuleType("block_attention"); exec(base64.b64decode(SRC).decode(), M.__dict__)
R = {"job": "cput_attn2", "passed": True, "cpu": cpu_info(), "cap": torch.backends.cpu.get_cpu_capability(), "torch": torch.__version__, "rows": []}; print("CPU", json.dumps(R["cpu"]), flush=True)
phys = int(os.environ.get("CPUT_PHYS", 0)) or (os.cpu_count() if R["cpu"].get("machine") in ("aarch64", "arm64", "ARM64") else max(1, os.cpu_count() // 2)); torch.set_num_threads(phys)
rep = lambda q, k, v: (k.repeat_interleave(q.shape[1] // k.shape[1], 1), v.repeat_interleave(q.shape[1] // k.shape[1], 1))
def flash(q, k, v): return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=q.shape[1] != k.shape[1])
def flash32(q, k, v): kk, vv = rep(q, k, v); return F.scaled_dot_product_attention(q.float(), kk.float(), vv.float(), is_causal=True).to(q.dtype)
def blk(rows, mb, dt):
    def f(q, k, v): M.ROWS, M.SCORE_BYTES = rows, int(mb * (1 << 20)); return M.block_attention(q, k, v)
    return f
bf, f32 = torch.bfloat16, torch.float32
S = {"Qwen 2x64": (2, 16, 8, 64, 128), "Qwen 2x128": (2, 16, 8, 128, 128), "Qwen 2x256": (2, 16, 8, 256, 128), "Qwen 2x512": (2, 16, 8, 512, 128), "Llama 2x512": (2, 32, 8, 512, 64), "Gemma3 2x512": (2, 4, 1, 512, 256), "Qwen 2x1024": (2, 16, 8, 1024, 128), "Qwen 1x2048": (1, 16, 8, 2048, 128)}
if "CPUT_DRY" in os.environ: S = {"tiny": (2, 4, 2, 200, 32)}
for name, (B, H, KV, L, D) in S.items():
    torch.manual_seed(0); t = [torch.randn(B, h, L, D) * s for h, s in ((H, 2.0), (KV, 2.0), (KV, 1.0))]; g = torch.randn(B, H, L, D)
    q, k, v = (x.to(bf).double().requires_grad_() for x in t); kk, vv = rep(q, k, v); y = F.scaled_dot_product_attention(q, kk, vv, is_causal=True); y.backward(g.to(bf).double()); ref = [y.detach(), q.grad, k.grad, v.grad]
    arms = {"flash bf16": (flash, bf), "bf16 in, flash fp32": (flash32, bf), "flash fp32": (flash, f32)}
    for rows, mb in ((128, 4), (128, 16), (64, 1), (64, 2), (64, 4), (64, 16), (32, 2)): arms[f"bf16 in, fp32 r{rows} m{mb}"] = (blk(rows, mb, f32), bf)
    for n, (f, dt) in arms.items():
        try:
            x = [z.detach().clone().to(dt).requires_grad_() for z in t]; gg = g.to(dt); fw = bw = 1e9; s0 = time.perf_counter()
            while time.perf_counter() - s0 < a.sec or fw > 1e8:
                for z in x: z.grad = None
                t0 = time.perf_counter(); y = f(*x); t1 = time.perf_counter(); y.backward(gg); t2 = time.perf_counter(); fw, bw = min(fw, t1 - t0), min(bw, t2 - t1)
            err = [float((c.double() - r).norm() / r.norm()) for c, r in zip([y.detach()] + [z.grad for z in x], ref)]
            row = dict(shape=name, arm=n, fwd_ms=round(fw * 1e3, 2), bwd_ms=round(bw * 1e3, 2), sum_ms=round((fw + bw) * 1e3, 2), err=[f"{e:.1e}" for e in err])
        except Exception as e: row = dict(shape=name, arm=n, error=repr(e)[:200])
        R["rows"].append(row); print(json.dumps(row), flush=True); json.dump(R, open(a.out, "w"))
