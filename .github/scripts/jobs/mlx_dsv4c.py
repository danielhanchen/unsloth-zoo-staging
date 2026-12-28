"""Time of V4's 42 pool-of-4 compressors for one reply token: base, first (the first version of the patch), head."""
import argparse, json, statistics, subprocess, sys, time

FIRST = 'def _ensure_deepseek_v4_pool_overlap(model_type) -> None:\n    """V4 blends each pool of 4 tokens with the 4 before; mlx-vlm\'s cache forgets those between calls, so for every pool of a reply."""\n    if model_type != "deepseek_v4":\n        return\n    try:\n        from mlx_vlm.models.cache import BatchPoolingCache, PoolingCache\n        from mlx_vlm.models.deepseek_v4 import language\n    except ImportError:\n        return\n    if getattr(language, "_unsloth_pool_overlap", False):\n        return\n    import mlx.core as mx\n\n    def windows(cache, rows):\n        """Per row: its last full window, keyed by the row\'s pool count, and all since a draft began, as that may be rejected."""\n        held = getattr(cache, "_unsloth_windows", None)\n        if held is None:\n            held = cache._unsloth_windows = [{} for _ in range(rows)]\n        return held\n\n    class Overlap:\n        """A pooling cache that puts the window before in front of the new ones, and drops the pool that starts with it."""\n\n        def __init__(self, cache):\n            self.cache, self.ahead = cache, 0\n\n        def accumulate_windows(self, kv, gate, offset):\n            cache, ratio, rows = self.cache, self.cache.ratio, kv.shape[0]\n            ready_kv, ready_gate, base = cache.accumulate_windows(kv, gate, offset)\n            count = ready_kv.shape[1] // ratio\n            if not count:\n                return ready_kv, ready_gate, base\n            if isinstance(cache, BatchPoolingCache):\n                pools = list(cache._pool_lengths)\n                new = [(done - left) // ratio - pool for done, left, pool in zip(cache._processed, cache.remainder, pools)]\n            else:\n                pools, new = [cache.offset] * rows, [count] * rows\n            held = windows(cache, rows)\n            before = [row.get(pool) for row, pool in zip(held, pools)]\n            draft = getattr(cache, "_speculation", None)\n            for i, row in enumerate(held):\n                first = last = pools[i] + new[i]\n                if draft is not None:\n                    first = draft["pool_lengths"][i] if "pool_lengths" in draft else draft["pooled_length"]\n                for end in range(max(first, pools[i] + 1), last + 1):\n                    part = slice((end - pools[i] - 1) * ratio, (end - pools[i]) * ratio)\n                    row[end] = mx.contiguous(ready_kv[i, part]), mx.contiguous(ready_gate[i, part])\n                held[i] = {end: window for end, window in row.items() if end >= first}\n            if not any(before):\n                return ready_kv, ready_gate, base\n            self.ahead = 1\n            # A row without one: weight 0 in the next pool, and finite, as -inf gives the dropped pool NaN gradients.\n            empty = mx.zeros_like(ready_kv[0, :ratio]), mx.full(ready_gate[0, :ratio].shape, -1e4, dtype = ready_gate.dtype)\n            before_kv, before_gate = (mx.stack(part) for part in zip(*(window or empty for window in before)))\n            return mx.concatenate([before_kv, ready_kv], axis = 1), mx.concatenate([before_gate, ready_gate], axis = 1), base - ratio\n\n        def update_and_fetch(self, pooled):\n            return self.cache.update_and_fetch(pooled[:, self.ahead:])\n\n    stock_call = language.Compressor.__call__\n\n    def __call__(self, x, pool_cache, offset):\n        if self.overlap and isinstance(pool_cache, (PoolingCache, BatchPoolingCache)):\n            pool_cache = Overlap(pool_cache)\n        return stock_call(self, x, pool_cache, offset)\n\n    language.Compressor.__call__ = __call__\n\n    # The windows follow their rows through batches.\n    stock_filter, stock_extend, stock_extract = BatchPoolingCache.filter, BatchPoolingCache.extend, BatchPoolingCache.extract\n    stock_merge = BatchPoolingCache.merge.__func__\n\n    def filter(self, batch_indices):\n        held = windows(self, len(self.remainder))\n        self._unsloth_windows = [held[i] for i in (batch_indices.tolist() if isinstance(batch_indices, mx.array) else batch_indices)]\n        stock_filter(self, batch_indices)\n\n    def extend(self, other):\n        self._unsloth_windows = windows(self, len(self.remainder)) + windows(other, len(other.remainder))\n        stock_extend(self, other)\n\n    def extract(self, idx):\n        cache = stock_extract(self, idx)\n        cache._unsloth_windows = [dict(windows(self, len(self.remainder))[idx])]\n        return cache\n\n    def merge(cls, caches, *args, **kwargs):\n        cache = stock_merge(cls, caches, *args, **kwargs)\n        cache._unsloth_windows = [dict(windows(row, 1)[0]) for row in caches]\n        return cache\n\n    BatchPoolingCache.filter, BatchPoolingCache.extend, BatchPoolingCache.extract = filter, extend, extract\n    BatchPoolingCache.merge = classmethod(merge)\n\n    # In the state too: callers evaluate it, and an unevaluated window would hold its whole prompt chunk.\n    def packed(cache):\n        return [[(end, *window) for end, window in row.items()] for row in getattr(cache, "_unsloth_windows", None) or ()]\n\n    def unpacked(rows):\n        return [{end: tuple(window) for end, *window in row} for row in rows] or None\n\n    def with_windows(stock):\n        def write(self, value):\n            stock.fset(self, value[:3])\n            self._unsloth_windows = unpacked(value[3] if len(value) > 3 else ())\n\n        return property(lambda self: (*stock.fget(self), rows) if any(rows := packed(self)) else stock.fget(self), write)\n\n    PoolingCache.state, BatchPoolingCache.state = with_windows(PoolingCache.state), with_windows(BatchPoolingCache.state)\n\n    if "prefix_cache_snapshot" in vars(PoolingCache):\n        stock_snapshot, stock_restore = PoolingCache.prefix_cache_snapshot, PoolingCache.prefix_cache_restore\n\n        def prefix_cache_restore(self, snapshot):\n            stock_restore(self, snapshot)\n            self._unsloth_windows = unpacked(snapshot.get("windows", ()))\n\n        PoolingCache.prefix_cache_snapshot = lambda self: {**stock_snapshot(self), "windows": packed(self)}\n        PoolingCache.prefix_cache_restore = prefix_cache_restore\n    language._unsloth_pool_overlap = True\n\n\n'


def arm(name, rows, tokens=600):
    import mlx.core as mx
    from mlx_vlm.models.cache import CacheList, KVCache, PoolingCache, RotatingKVCache
    from mlx_vlm.models.deepseek_v4 import language
    from mlx_vlm.models.deepseek_v4.config import ModelConfig
    from unsloth_zoo.mlx import loader
    wrap = lambda _, c: (None, c.caches[0], c.caches[1])
    if name == "first":
        ns = {}; exec(FIRST, ns); ns["_ensure_deepseek_v4_pool_overlap"]("deepseek_v4")
    if name == "head":
        loader._ensure_deepseek_v4_pool_overlap("deepseek_v4")
        f = language.SparseCompressedAttention._attend
        w = f.__closure__[f.__code__.co_freevars.index("wrap")].cell_contents
        wrap = lambda _, c: w(None, CacheList(KVCache(), *c.caches))
    cfg = ModelConfig(hidden_size=256, qk_rope_head_dim=64, compress_ratios=[4], num_hidden_layers=1)
    dt = mx.float32 if mx.default_device() == mx.cpu else mx.bfloat16
    comps = [(language.Compressor(cfg, 4, 512), language.Compressor(cfg, 4, 128)) for _ in range(21)]
    for pair in comps:
        for c in pair:
            c.set_dtype(dt)
    x = mx.random.normal((1, 1200, 256)).astype(dt); mx.eval(x, [c.parameters() for p in comps for c in p])
    new = lambda: CacheList(PoolingCache(4), PoolingCache(4), *([RotatingKVCache(max_size=5), RotatingKVCache(max_size=5)] if name == "head" else []))
    def prefilled():
        cs = [new() for _ in comps]
        for (a, b), c in zip(comps, cs):
            _, p, i = wrap(None, c)
            mx.eval(a(x[:, :101], p, 0), b(x[:, :101], i, 0), c.state)
        return cs
    if rows == 1:
        cs = prefilled()
    else:
        cs = [CacheList.merge(list(layer)) for layer in zip(*[prefilled() for _ in range(rows)])]
    y = mx.repeat(x, rows, 0); mx.eval(y); ts = []
    for t in range(101, 101 + tokens):
        s = time.perf_counter(); out = []
        for (a, b), c in zip(comps, cs):
            _, p, i = wrap(None, c)
            out += [a(y[:, t:t + 1], p, t if rows == 1 else mx.full((rows,), t)), b(y[:, t:t + 1], i, t if rows == 1 else mx.full((rows,), t))]
        mx.eval(out, [c.state for c in cs]); ts.append(1e3 * (time.perf_counter() - s))
    ts = ts[len(ts) % 4 + 100:]
    fours = [sum(ts[i:i + 4]) / 4 for i in range(0, len(ts), 4)]
    return round(statistics.median(fours), 4)


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--arm"); p.add_argument("--rows", type=int); p.add_argument("--reps", type=int, default=4)
    p.add_argument("--out"); a = p.parse_args()
    if a.arm:
        print("MS", arm(a.arm, a.rows)); sys.exit()
    bad = 0; res = {}
    for rep in range(a.reps):
        for rows in (1, 4):
            for name in (("base", "first", "head") if rep % 2 == 0 else ("head", "first", "base")):
                r = subprocess.run([sys.executable, __file__, "--arm", name, "--rows", str(rows)], capture_output=True, text=True)
                v = [l for l in r.stdout.splitlines() if l.startswith("MS ")]
                if not v:
                    bad = 1; print(name, rows, "FAILED", r.stderr[-2500:], flush=True); continue
                res.setdefault(f"{name}/{rows}", []).append(float(v[0][3:]))
    for rows in (1, 4):
        for name in ("base", "first", "head"):
            v = res.get(f"{name}/{rows}")
            if v:
                extra = (statistics.median(v) - statistics.median(res[f"base/{rows}"])) / 42
                print(f"RESULT rows={rows} {name:5s} ms per token {v} median {statistics.median(v):.3f} | extra per compressor {extra:.4f} ms", flush=True)
    if a.out:
        open(a.out, "w").write(json.dumps(res))
    sys.exit(bad)
