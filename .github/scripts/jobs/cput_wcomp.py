"""Why the compiled GGUF decoder is slow on Windows: threads, compiler flags, OpenMP runtime, compiler. One process per variant."""
import argparse, json, os, platform, statistics, subprocess, sys, tempfile, time
p = argparse.ArgumentParser(); p.add_argument("--out", default="out.json"); p.add_argument("--tiny", action="store_true"); p.add_argument("--child", action="store_true"); a = p.parse_args()
def med(f, n=9):
    t = []
    for _ in range(n): s = time.perf_counter(); f(); t.append((time.perf_counter() - s) * 1e3)
    return round(statistics.median(t[2:]), 2)
if a.child:
    import types, importlib.util, torch
    spec = importlib.util.find_spec("unsloth"); path = os.path.join(list(spec.submodule_search_locations)[0], "kernels", "gguf_reference.py")
    pk = types.ModuleType("k"); pk.__path__ = [os.path.dirname(path)]; sys.modules["k"] = pk
    s = importlib.util.spec_from_file_location("k.gguf_reference", path); R = importlib.util.module_from_spec(s); sys.modules["k.gguf_reference"] = R; s.loader.exec_module(R)
    r = {"threads": torch.get_num_threads()}
    if os.name == "nt": r["msvc"] = R._msvc_available()
    extra = os.environ.pop("X_CL", None)
    if extra: os.environ["CL"] = extra
    try:
        from torch._inductor.cpu_vec_isa import pick_vec_isa, valid_vec_isa_list
        r["isa"] = str(pick_vec_isa()); r["isas"] = [str(x) for x in valid_vec_isa_list()]
    except Exception as e: r["isa"] = repr(e)[:200]
    shape, tid = (3072, 1024), R.GGML_TYPE_IDS["Q4_K"]
    packed = torch.randint(0, 256, (shape[0] * R.row_bytes(tid, shape[1]),), dtype=torch.uint8, generator=torch.Generator().manual_seed(0))
    for dt in (torch.bfloat16, torch.float32):
        n = str(dt)[6:]
        r[n + " eager"] = med(lambda: R.dequantize_gguf(packed, tid, shape, dt))
        os.environ["UNSLOTH_CPU_GGUF_COMPILE_DEQUANT"] = "0.0000001"
        f = lambda: R.dequantize_gguf(packed, tid, shape, dt, fast_cpu=True)
        f(); s = time.perf_counter(); f(); r[n + " compile s"] = round(time.perf_counter() - s, 1); f()
        r[n + " compiled"] = med(f, 15)
        T = torch.get_num_threads(); w = torch.randn(512, 512)
        def after():  # another OpenMP pool was just busy, as between the matmuls of a step
            w @ w; s = time.perf_counter(); f(); return time.perf_counter() - s
        r[n + " compiled after matmul"] = round(statistics.median([after() for _ in range(15)]) * 1e3, 2)
        def eafter():
            w @ w; s = time.perf_counter(); R.dequantize_gguf(packed, tid, shape, dt); return time.perf_counter() - s
        r[n + " eager after matmul"] = round(statistics.median([eafter() for _ in range(15)]) * 1e3, 2)
        torch.set_num_threads(1); r[n + " eager 1 thread"] = med(lambda: R.dequantize_gguf(packed, tid, shape, dt)); r[n + " compiled 1 thread"] = med(f, 15); torch.set_num_threads(T)
        r[n + " ok"] = all(callable(v) for v in R._CPU_DECODERS[tid][1].values())
    if os.name == "nt":
        import psutil
        r["omp dlls"] = sorted({os.path.basename(m.path) for m in psutil.Process().memory_maps() if any(k in m.path.lower() for k in ("vcomp", "iomp", "omp140"))})
    json.dump(r, open(a.out, "w")); sys.exit(0)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "psutil"], check=False)
def cpu():
    try:
        if os.name == "nt": return subprocess.check_output(["powershell", "-c", "(Get-CimInstance Win32_Processor).Name"], text=True).strip()
        return [l.split(":")[1].strip() for l in subprocess.check_output(["lscpu"], text=True).splitlines() if l.startswith("Model name")][0]
    except Exception as e: return repr(e)
res = {"cpu": cpu(), "sys": platform.platform(), "arms": {}, "passed": True}; print(res["cpu"], flush=True)
V = {"default": {}, "blocktime 0": {"KMP_BLOCKTIME": "0"}, "threads 1 kernel": {"TORCHINDUCTOR_CPP_MIN_CHUNK_SIZE": "100000000"}}
if os.name == "nt":
    V.update({"Ob3 NDEBUG": {"X_CL": "/Ob3 /DNDEBUG"}, "openmp llvm": {"X_CL": "/openmp:llvm"}, "Ob3 fast": {"X_CL": "/Ob3 /DNDEBUG /fp:fast /Oi /GS- /Gy"},
              "clang-cl": {"CXX": "clang-cl"}, "passive": {"OMP_WAIT_POLICY": "PASSIVE", "KMP_BLOCKTIME": "0"}})
for n, e in V.items():
    d = tempfile.mkdtemp(); o = os.path.join(d, "o.json")
    env = {k: v for k, v in os.environ.items() if not k.startswith("UNSLOTH_")}; env.update(e, TORCHINDUCTOR_CACHE_DIR=d, UNSLOTH_IS_PRESENT="1", PYTHONUTF8="1")
    try:
        q = subprocess.run([sys.executable, os.path.abspath(__file__), "--child", "--out", o], env=env, capture_output=True, text=True, timeout=600, errors="replace")
        res["arms"][n] = json.load(open(o)) if os.path.exists(o) else q.stderr[-1500:]
    except Exception as x: res["arms"][n] = repr(x)[:300]
    print(n, res["arms"][n], flush=True)
json.dump(res, open(a.out, "w"), indent=1)
