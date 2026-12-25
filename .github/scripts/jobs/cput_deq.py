"""Micro: ms to decode one GGUF matrix on this CPU: eager as today, eager in small slices, compiled."""
import argparse, json, os, platform, statistics, subprocess, sys, time
p = argparse.ArgumentParser(); p.add_argument("--out", default="out.json"); p.add_argument("--tiny", action="store_true"); a = p.parse_args()
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "psutil"], check=False)
import importlib.util, torch
os.environ["UNSLOTH_IS_PRESENT"] = "1"
spec = importlib.util.find_spec("unsloth"); path = os.path.join(list(spec.submodule_search_locations)[0], "kernels", "gguf_reference.py")
import types
pk = types.ModuleType("k"); pk.__path__ = [os.path.dirname(path)]; sys.modules["k"] = pk
s = importlib.util.spec_from_file_location("k.gguf_reference", path); R = importlib.util.module_from_spec(s); sys.modules["k.gguf_reference"] = R; s.loader.exec_module(R)
def cpu():
    try:
        if os.name == "nt": return subprocess.check_output(["powershell", "-c", "(Get-CimInstance Win32_Processor).Name"], text=True).strip()
        return [l.split(":")[1].strip() for l in subprocess.check_output(["lscpu"], text=True).splitlines() if l.startswith("Model name")][0]
    except Exception as e: return repr(e)
res = {"cpu": cpu(), "sys": platform.platform(), "torch": torch.__version__, "threads": torch.get_num_threads(), "rows": []}
print(res, flush=True)
def med(f, n=9):
    t = []
    for _ in range(n): s = time.perf_counter(); f(); t.append((time.perf_counter() - s) * 1e3)
    return round(statistics.median(t[2:]), 2)
IDS = {n: R.GGML_TYPE_IDS[n] for n in ("Q4_0", "Q8_0", "Q4_K", "Q5_K", "Q6_K") if n in R.GGML_TYPE_IDS}
shape = (3072, 1024)
for name, tid in IDS.items():
    nb = shape[0] * R.row_bytes(tid, shape[1]); g = torch.Generator().manual_seed(0)
    packed = torch.randint(0, 256, (nb,), dtype=torch.uint8, generator=g)
    block, size = R.GGML_BLOCK[tid]; blocks = packed.reshape(-1, size); fn = R._DEQUANT[tid]; n = blocks.shape[0]
    for dt in (torch.bfloat16, torch.float32):
        def today(): return R.dequantize_gguf(packed, tid, shape, dt, fast_cpu=False)
        row = {"type": name, "dtype": str(dt)[6:], "today": med(today)}
        want = today()
        for e in (13, 14, 15, 16, 17, 18, 20):
            step = max(1, (1 << e) // block)
            def tiles():
                out = torch.empty((n, block), dtype=dt)
                for st in range(0, n, step): out[st:st + step].copy_(fn(blocks[st:st + step]))
                return out.reshape(shape)
            row[f"2^{e}"] = med(tiles)
            got = tiles(); assert torch.equal(torch.nan_to_num(got.float()), torch.nan_to_num(want.float()))
        # one thread per slice stream
        from concurrent.futures import ThreadPoolExecutor
        T = torch.get_num_threads()
        for e in (15, 16, 17):
            step = max(1, (1 << e) // block)
            pool = ThreadPoolExecutor(T, initializer=lambda: torch.set_num_threads(1))
            def par():
                out = torch.empty((n, block), dtype=dt); per = -(-n // T)
                def w(i):
                    for st in range(i * per, min(n, (i + 1) * per), step):
                        en = min(st + step, (i + 1) * per, n); out[st:en].copy_(fn(blocks[st:en]))
                list(pool.map(w, range(T))); return out.reshape(shape)
            row[f"pool 2^{e}"] = med(par); pool.shutdown()
            torch.set_num_threads(T)
        os.environ["UNSLOTH_CPU_GGUF_COMPILE_DEQUANT"] = "0.0001"
        def comp(): return R.dequantize_gguf(packed, tid, shape, dt, fast_cpu=True)
        try:
            for _ in range(3): comp()
            row["compiled"] = med(comp); row["state"] = str({k: type(v).__name__ for k, v in (R._CPU_DECODERS[tid][1] or {}).items()})
        except Exception as ex: row["compiled"] = repr(ex)[:100]
        w = torch.randn(shape, dtype=dt); x = torch.randn(1024, 1024, dtype=dt)
        row["matmul 1024 rows"] = med(lambda: x @ w.T)
        res["rows"].append(row); print(row, flush=True)
res["passed"] = True
json.dump(res, open(a.out, "w"), indent=1)
