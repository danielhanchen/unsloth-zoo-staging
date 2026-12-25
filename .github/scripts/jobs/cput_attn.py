"""Training attention on the CPU: torch's flash kernel against explicit GEMMs, forward and backward, with the error against float64."""
import argparse, json, math, os, sys, time
p = argparse.ArgumentParser(); p.add_argument("--out", required=True); p.add_argument("--tiny", action="store_true"); p.add_argument("--sec", type=float, default=1.5)
a = p.parse_args(); a.out = os.path.abspath(a.out); sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cput_bench import cpu_info
import torch, torch.nn.functional as F
R = {"job": "cput_attn", "passed": True, "cpu": cpu_info(), "torch": torch.__version__, "rows": []}; print("CPU", json.dumps(R["cpu"]), flush=True)
phys = int(os.environ.get("CPUT_PHYS", 0)) or (os.cpu_count() if R["cpu"].get("machine") in ("aarch64", "arm64") else max(1, os.cpu_count() // 2))
torch.set_num_threads(phys); lp = torch.ops.mkldnn._linear_pointwise
def bmm_lp(x, y):    # per head oneDNN fp32: x (n, r, k) @ y (n, k, c)
    out = torch.empty(x.shape[0], x.shape[1], y.shape[2])
    yt = y.transpose(1, 2).contiguous()
    for i in range(x.shape[0]): out[i] = lp(x[i], yt[i], None, "none", [], "")
    return out
def make(mm, dt, blocks):
    """Causal attention in `blocks` row blocks, GEMMs by mm in dtype dt, softmax and its gradient in fp32. P is recomputed."""
    def probs(q, k, s, e, scale):
        z = mm(q[:, s:e], k[:, :e].transpose(1, 2)).float().mul_(scale)
        z.masked_fill_(MASK[s:e, :e], float("-inf")); return z.softmax(-1)
    class A(torch.autograd.Function):
        @staticmethod
        def forward(ctx, q, k, v):
            ctx.save_for_backward(q, k, v); B, H, L, D = q.shape; G = H // k.shape[1]
            Q = q.reshape(B * H, L, D).to(dt); K = k.repeat_interleave(G, 1).reshape(B * H, L, D).to(dt); V = v.repeat_interleave(G, 1).reshape(B * H, L, D).to(dt)
            out = torch.empty(B * H, L, D, dtype=q.dtype); n = -(-L // blocks)
            for s in range(0, L, n):
                e = min(L, s + n); out[:, s:e] = mm(probs(Q, K, s, e, D ** -0.5).to(dt), V[:, :e])
            return out.view(B, H, L, D)
        @staticmethod
        def backward(ctx, g):
            q, k, v = ctx.saved_tensors; B, H, L, D = q.shape; G = H // k.shape[1]; sc = D ** -0.5
            Q = q.reshape(B * H, L, D).to(dt); K = k.repeat_interleave(G, 1).reshape(B * H, L, D).to(dt); V = v.repeat_interleave(G, 1).reshape(B * H, L, D).to(dt); g = g.reshape(B * H, L, D).to(dt)
            dq = torch.empty(B * H, L, D); dk = torch.zeros(B * H, L, D); dv = torch.zeros(B * H, L, D); n = -(-L // blocks)
            for s in range(0, L, n):
                e = min(L, s + n); P = probs(Q, K, s, e, sc); gs = g[:, s:e]
                dv[:, :e] += mm(P.to(dt).transpose(1, 2), gs)
                dP = mm(gs, V[:, :e].transpose(1, 2)).float(); dP -= (dP * P).sum(-1, keepdim=True); dP *= P; dP *= sc; dZ = dP.to(dt)
                dq[:, s:e] = mm(dZ, K[:, :e]); dk[:, :e] += mm(dZ.transpose(1, 2), Q[:, s:e])
            red = lambda t: t.view(B, H // G, G, L, D).sum(2)
            return dq.view(B, H, L, D).to(q.dtype), red(dk).to(q.dtype), red(dv).to(q.dtype)
    return A.apply
def flash(q, k, v): return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=q.shape[1] != k.shape[1])
def flash_rep(q, k, v): G = q.shape[1] // k.shape[1]; return F.scaled_dot_product_attention(q, k.repeat_interleave(G, 1), v.repeat_interleave(G, 1), is_causal=True)
def flash32(q, k, v): return flash_rep(q.float(), k.float(), v.float()).to(q.dtype)
for name, (B, H, KV, L, D) in {"Qwen3-0.6B 512": (2, 16, 8, 512, 128), "Llama-1B 512": (2, 32, 8, 512, 64), "Gemma3-1B 512": (2, 4, 1, 512, 256), "Qwen3-0.6B 256": (2, 16, 8, 256, 128), "Qwen3-0.6B 2048": (1, 16, 8, 2048, 128)}.items():
    torch.manual_seed(0); MASK = torch.ones(L, L, dtype=torch.bool).triu(1)
    t = [torch.randn(B, h, L, D) * s for h, s in ((H, 2.0), (KV, 2.0), (KV, 1.0))]; g = torch.randn(B, H, L, D)
    q, k, v = (x.bfloat16().double().requires_grad_() for x in t); y = flash_rep(q, k, v); y.backward(g.bfloat16().double()); ref = [y.detach(), q.grad, k.grad, v.grad]
    arms = {"flash bf16 (now)": (flash, torch.bfloat16), "flash bf16, K/V repeated": (flash_rep, torch.bfloat16), "flash fp32": (flash32, torch.bfloat16)}
    for b in (1, 2, 4):
        arms[f"bf16 bmm, {b} blocks"] = (make(torch.bmm, torch.bfloat16, b), torch.bfloat16)
        arms[f"fp32 bmm, {b} blocks"] = (make(torch.bmm, torch.float32, b), torch.bfloat16)
        arms[f"fp32 oneDNN per head, {b} blocks"] = (make(bmm_lp, torch.float32, b), torch.bfloat16)
    for n, (f, dt) in arms.items():
        try:
            x = [z.to(dt).requires_grad_() for z in t]; gg = g.to(dt); fw = bw = 1e9; s0 = time.perf_counter()
            while time.perf_counter() - s0 < a.sec or fw > 1e8:
                for z in x: z.grad = None
                t0 = time.perf_counter(); y = f(*x); t1 = time.perf_counter(); y.backward(gg); t2 = time.perf_counter(); fw, bw = min(fw, t1 - t0), min(bw, t2 - t1)
            err = [float((c.double() - r).norm() / r.norm()) for c, r in zip([y.detach()] + [z.grad for z in x], ref)]
            row = dict(shape=name, arm=n, fwd_ms=round(fw * 1e3, 2), bwd_ms=round(bw * 1e3, 2), sum_ms=round((fw + bw) * 1e3, 2), err=[f"{e:.1e}" for e in err])
        except Exception as e: row = dict(shape=name, arm=n, error=repr(e)[:200])
        R["rows"].append(row); print(json.dumps(row), flush=True); json.dump(R, open(a.out, "w"))
