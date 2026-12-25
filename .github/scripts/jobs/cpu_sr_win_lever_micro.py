"""R25 (G245): where the eager CPU bf16 SR AdamW step (the no-compiler path Windows keeps) spends its time, and
torch-only levers that keep it bit-identical: a preallocated float32 copy of the weight slice (the mixed-dtype
add_ otherwise allocates and casts a temporary per chunk), and worker threads over slices (as the native op does).

Noise offsets stay keyed by (seed, step, weight index, chunk index) with the platform's chunk size; slices are
sub-ranges of a chunk reading the table at offset + (slice start - chunk start), exactly as the native op.

Timing uses ONE optimizer (all arms step the same weights: the step's cost is value-independent), so memory stays
at one copy; bit-identity is checked separately on a small model, each arm from the same start for 3 steps.

    python jobs/cpu_sr_win_lever_micro.py --out v.json
"""
import argparse, collections, concurrent.futures, json, os, platform, statistics, sys, threading, time
import torch

H, I, Q, KV, V = 1024, 3072, 2048, 1024, 151936


def shapes(layers, vocab = V):
    return [(vocab, H)] + [(Q, H), (KV, H), (KV, H), (H, Q), (I, H), (I, H), (H, I), (H,), (H,), (128,), (128,)] * layers + [(H,)]


def adam(sr, optimizer, u, grad, m, v, mx, step, group):
    beta1, beta2 = (float(b) for b in group["betas"])
    torch._fused_adamw_(
        [u], [grad], [m], [v], [mx] if mx is not None else [], [step],
        lr = float(group["lr"]), beta1 = beta1, beta2 = beta2, weight_decay = 0.0, eps = float(group["eps"]),
        amsgrad = mx is not None, maximize = bool(group.get("maximize", False)),
        grad_scale = getattr(optimizer, "grad_scale", None),
    )


def slices_of(sr, n, t, index, seed, slice_size):
    """(start, size, table offset) per slice; chunk semantics as the native op."""
    out = []
    for chunk, s0 in enumerate(range(0, n, sr._CHUNK)):
        off = sr._chunk_offset(seed, t, index, chunk)
        for s in range(s0, min(n, s0 + sr._CHUNK), slice_size):
            out.append((s, min(slice_size, n - s), off + (s - s0)))
    return out


class Scratch:
    def __init__(self, size):
        self.u = torch.zeros(size, dtype = torch.bfloat16)
        self.f = torch.empty(size, dtype = torch.float32)
        self.w32 = torch.empty(size, dtype = torch.float32)


def run_slice(sr, optimizer, sc, weight, grad, m, v, mx, step, group, decay, table, s, size, off, prealloc, strided,
              prof = None):
    u, f = sc.u[:size], sc.f[:size]
    bits = sc.f.view(torch.int32)[:size]
    T = time.perf_counter
    t0 = T() if prof is not None else 0
    u.zero_()
    if prof is not None: t1 = T(); prof["zero"] += t1 - t0; t0 = t1
    adam(sr, optimizer, u, grad[s:s + size], m[s:s + size], v[s:s + size],
         mx[s:s + size] if mx is not None else None, step, group)
    if prof is not None: t1 = T(); prof["fused_adamw"] += t1 - t0; t0 = t1
    f.copy_(u)
    if prof is not None: t1 = T(); prof["upcast_u"] += t1 - t0; t0 = t1
    if prealloc:
        w32 = sc.w32[:size]
        w32.copy_(weight[s:s + size])
        if prof is not None: t1 = T(); prof["upcast_w"] += t1 - t0; t0 = t1
        f.add_(w32, alpha = decay)
    else:
        f.add_(weight[s:s + size], alpha = decay)
    if prof is not None: t1 = T(); prof["decay_add"] += t1 - t0; t0 = t1
    bits.add_(table[off:off + size])
    if prof is not None: t1 = T(); prof["noise_add"] += t1 - t0; t0 = t1
    if strided:
        weight.view(torch.int16)[s:s + size].copy_(sc.f.view(torch.int16)[1:2 * size:2])
        if prof is not None: t1 = T(); prof["trunc_write"] += t1 - t0; t0 = t1
    else:
        bits.bitwise_and_(-65536)
        if prof is not None: t1 = T(); prof["trunc_and"] += t1 - t0; t0 = t1
        weight[s:s + size].copy_(f)
        if prof is not None: t1 = T(); prof["write_w"] += t1 - t0; t0 = t1


def make_group_step(sr, workers = 0, slice_log2 = None, prealloc = True, strided = True, single_thread = False,
                    prof = None):
    """A replacement for sr._step_group_native: the whole group in torch ops, optionally on worker threads."""
    slice_size = sr._CHUNK if slice_log2 is None else min(sr._CHUNK, 1 << slice_log2)
    pool = concurrent.futures.ThreadPoolExecutor(workers) if workers > 1 else None
    local = threading.local()

    def scratch():
        sc = getattr(local, "sc", None)
        if sc is None:
            sc = local.sc = Scratch(slice_size)
        return sc

    @torch.no_grad()
    def group_step(optimizer, params, indices, group, seed):
        amsgrad = bool(group.get("amsgrad", False))
        decay = 1.0 - float(group["lr"]) * float(group["weight_decay"])
        table = sr._noise_table()
        work = []
        for p in params:
            state = sr._init_state(optimizer, p, group)
            state["step"] += 1
            t = int(state["step"].item())
            index = indices.setdefault(id(p), len(indices))
            weight, grad = p.detach().view(-1), p.grad.view(-1)
            m, v = state["exp_avg"].view(-1), state["exp_avg_sq"].view(-1)
            mx = state["max_exp_avg_sq"].view(-1) if amsgrad else None
            for s, size, off in slices_of(sr, weight.numel(), t, index, seed, slice_size):
                work.append((weight, grad, m, v, mx, state["step"], s, size, off))
        if pool is None:
            sc = scratch()
            for (weight, grad, m, v, mx, step, s, size, off) in work:
                run_slice(sr, optimizer, sc, weight, grad, m, v, mx, step, group, decay, table, s, size, off,
                          prealloc, strided, prof)
            return True
        nxt = iter(range(len(work)))
        lock = threading.Lock()
        before = torch.get_num_threads()

        def worker():
            if single_thread:
                torch.set_num_threads(1)
            sc = scratch()
            while True:
                with lock:
                    k = next(nxt, None)
                if k is None:
                    return
                weight, grad, m, v, mx, step, s, size, off = work[k]
                run_slice(sr, optimizer, sc, weight, grad, m, v, mx, step, group, decay, table, s, size, off,
                          prealloc, strided)

        try:
            for f in [pool.submit(worker) for _ in range(workers)]:
                f.result()
        finally:
            if single_thread:
                torch.set_num_threads(before)
        return True

    return group_step


def variants(sr, threads):
    w = max(2, threads)
    return {
        "pre": dict(prealloc = True, strided = False),
        "pre_str": dict(prealloc = True, strided = True),
        "pre_str_s17": dict(prealloc = True, strided = True, slice_log2 = 17),
        f"thr{w}_s17": dict(prealloc = True, strided = True, slice_log2 = 17, workers = w),
        f"thr{w}_s17_1t": dict(prealloc = True, strided = True, slice_log2 = 17, workers = w, single_thread = True),
        f"thr{2 * w}_s17_1t": dict(prealloc = True, strided = True, slice_log2 = 17, workers = 2 * w,
                                   single_thread = True),
        f"thr{w}_s19_1t": dict(prealloc = True, strided = True, workers = w, single_thread = True),
    }


def build(sr, base, grads):
    ps = [torch.nn.Parameter(x.clone()) for x in base]
    for p, g in zip(ps, grads):
        p.grad = g
    opt = torch.optim.AdamW(ps, lr = 2e-5, weight_decay = 0.01, fused = True)
    assert sr.enable_cpu_bf16_stochastic_rounding(opt, seed = 0)
    return ps, opt


def bitwise(sr, kinds, eager_group):
    gen = torch.Generator().manual_seed(1)
    shp = shapes(2, vocab = 3000) + [(1000003,), (7,)]  # odd sizes: tails mid-chunk and below a vector
    base = [(torch.randn(s, generator = gen) * 0.02).to(torch.bfloat16) for s in shp]
    grads = [(torch.randn(s, generator = gen) * 1e-3).to(torch.bfloat16) for s in shp]
    ref = None
    out = {}
    for name, fn in [("eager", eager_group)] + list(kinds.items()):
        ps, opt = build(sr, base, grads)
        sr._step_group_native = fn
        for _ in range(3):
            opt.step()
        got = [p.detach().clone() for p in ps] + [opt.state[p][k].clone() for p in ps for k in ("exp_avg", "exp_avg_sq")]
        if ref is None:
            ref = got
            moved = sum(int((p.detach() != b).sum()) for p, b in zip(ps, base))
            out["eager_moved"] = moved
        else:
            out[name] = all(torch.equal(a, b) for a, b in zip(ref, got))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type = int, default = 28)
    ap.add_argument("--reps", type = int, default = 7)
    ap.add_argument("--out", default = "cpu_sr_win_lever_micro.json")
    ap.add_argument("--tiny", action = "store_true", help = "ignored (staging passes it to every job)")
    a = ap.parse_args()
    os.environ["UNSLOTH_CPU_SR_NATIVE"] = "0"  # the no-compiler path on every OS
    from unsloth_zoo.cpu import stochastic_rounding as sr
    native = sr._step_group_native
    threads = torch.get_num_threads()
    rep = {"torch": torch.__version__, "platform": platform.platform(), "machine": platform.machine(),
           "cpu_count": os.cpu_count(), "threads": threads, "chunk": sr._CHUNK, "layers": a.layers,
           "parallel_info": torch.__config__.parallel_info().splitlines()[:12]}

    def eager_group(optimizer, params, indices, group, seed):
        for p in params:
            sr._step_bf16_weight(optimizer, p, indices.setdefault(id(p), len(indices)), group, seed)
        return True

    kinds = {k: make_group_step(sr, **kw) for k, kw in variants(sr, threads).items()}
    rep["bitwise_equal_to_eager"] = bitwise(sr, kinds, eager_group)
    print(json.dumps(rep["bitwise_equal_to_eager"]), flush = True)

    gen = torch.Generator().manual_seed(0)
    base = [(torch.randn(s, generator = gen) * 0.02).to(torch.bfloat16) for s in shapes(a.layers)]
    grads = [(torch.randn(s, generator = gen) * 1e-3).to(torch.bfloat16) for s in shapes(a.layers)]
    rep["params"] = sum(x.numel() for x in base)
    ps, opt = build(sr, base, grads)
    del base

    # Per-op breakdown of the eager structure (one chunk per slice, mixed-dtype add, and + copy), 2 steps.
    prof = collections.defaultdict(float)
    profiled = make_group_step(sr, prealloc = False, strided = False, prof = prof)
    sr._step_group_native = profiled
    opt.step()
    prof.clear()
    t = time.perf_counter()
    for _ in range(2):
        opt.step()
    total = (time.perf_counter() - t) * 500
    rep["eager_breakdown_ms"] = {k: round(x * 500, 1) for k, x in prof.items()}
    rep["eager_breakdown_ms"]["_step_total"] = round(total, 1)
    prof2 = collections.defaultdict(float)
    sr._step_group_native = make_group_step(sr, prealloc = True, strided = True, prof = prof2)
    opt.step()
    prof2.clear()
    for _ in range(2):
        opt.step()
    rep["pre_str_breakdown_ms"] = {k: round(x * 500, 1) for k, x in prof2.items()}

    arms = ["rtn", "eager"] + list(kinds) + ["rtn2", "eager2"]

    def one(arm):
        kind = arm[:-1] if arm.endswith("2") else arm
        os.environ["UNSLOTH_BF16_STOCHASTIC_ROUNDING"] = "0" if kind == "rtn" else "1"
        sr._step_group_native = eager_group if kind in ("eager", "rtn") else kinds[kind]
        t = time.perf_counter()
        opt.step()
        return (time.perf_counter() - t) * 1e3

    times = {arm: [] for arm in arms}
    for arm in arms:
        one(arm)  # warm-up: scratch, pools
    for r in range(a.reps):
        for arm in (arms if r % 2 == 0 else arms[::-1]):
            times[arm].append(one(arm))
    sr._step_group_native = native
    out = {arm: {"median_ms": round(statistics.median(x), 1), "min_ms": round(min(x), 1), "max_ms": round(max(x), 1)}
           for arm, x in times.items()}
    b, e = out["rtn"]["median_ms"], out["eager"]["median_ms"]
    for arm in arms:
        out[arm]["vs_rtn_pct"] = round(100 * (out[arm]["median_ms"] / b - 1), 1)
        out[arm]["vs_eager_pct"] = round(100 * (out[arm]["median_ms"] / e - 1), 1)
    rep["arms"] = out
    rep["aa_rtn_pct"] = round(100 * (out["rtn2"]["median_ms"] / b - 1), 2)
    rep["aa_eager_pct"] = round(100 * (out["eager2"]["median_ms"] / e - 1), 2)
    rep["threads_after"] = torch.get_num_threads()
    print(json.dumps(rep, indent = 1), flush = True)
    with open(a.out, "w") as fh:
        json.dump(rep, fh, indent = 1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
