"""What malloc_trim(0) costs inside a heap reuse scope after the unpacked weights of a model were freed, and what the next step pays to get the pages back."""
import unsloth, time, torch, psutil, os
from unsloth_zoo.cpu import runtime
me = psutil.Process(); rss_now = lambda: round(me.memory_info().rss / 2 ** 30, 2); R["trim"] = []
def fill(sizes): return [torch.zeros(n, dtype=torch.float32) for n in sizes]
def shapes(h, ff, layers, q, v): return [n for _ in range(layers) for n in (h * q, h * v, h * v, h * q, h * ff, h * ff, h * ff)]
M = {"Qwen3-0.6B": shapes(1024, 3072, 28, 2048, 1024), "Qwen3-1.7B": shapes(2048, 6144, 28, 2048, 1024), "Qwen3-4B (half of it)": shapes(2560, 9728, 18, 4096, 1024)}
libc = runtime._heap_reuse_eligible()[0]
with runtime.cpu_heap_reuse() as (on, why):
    for name, sizes in M.items():
        for i in range(3):
            t = time.perf_counter(); w = fill(sizes); a = time.perf_counter() - t; full = rss_now(); end = torch.ones(1 << 16); del w
            t = time.perf_counter(); w = fill(sizes); b = time.perf_counter() - t; del w
            t = time.perf_counter(); r = libc.malloc_trim(0); c = time.perf_counter() - t; low = rss_now()
            t = time.perf_counter(); libc.malloc_trim(0); d = time.perf_counter() - t; del end
            R["trim"].append(dict(model=name, gb=round(4 * sum(sizes) / 2 ** 30, 2), first=round(a, 3), reused=round(b, 3), trim=round(c, 4), trim_again=round(d, 4), rss_full=full, rss_after=low, on=on))
print(*R["trim"], sep="\n")
