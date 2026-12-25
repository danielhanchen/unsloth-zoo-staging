"""Where a CPU load's memory sits on Windows: working set, private and mapped parts, free RAM, per stage."""
import argparse, json, os, subprocess, sys, time
p = argparse.ArgumentParser(); p.add_argument("--out", required=True); p.add_argument("--tiny", action="store_true"); p.add_argument("--child", default=""); a = p.parse_args(); a.out = os.path.abspath(a.out); sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
MODEL = os.environ.get("CPUT_MODEL", "unsloth/gemma-4-E2B-it-unsloth-bnb-4bit")
def child():
    import unsloth, unsloth_zoo, torch, psutil, collections
    from unsloth import FastModel
    from unsloth_zoo.cpu import runtime, trainer, loader
    P = psutil.Process(); t0 = time.time()
    def regions():
        if sys.platform != "win32": return {}
        import ctypes; from ctypes import wintypes as w
        class R(ctypes.Structure): _fields_ = [("base", ctypes.c_void_p), ("alloc", ctypes.c_void_p), ("ap", w.DWORD), ("part", w.WORD), ("size", ctypes.c_size_t), ("state", w.DWORD), ("prot", w.DWORD), ("type", w.DWORD)]
        k = ctypes.WinDLL("kernel32"); k.VirtualQuery.argtypes = (ctypes.c_void_p, ctypes.POINTER(R), ctypes.c_size_t); k.VirtualQuery.restype = ctypes.c_size_t
        ps = ctypes.WinDLL("psapi"); ps.GetMappedFileNameW.argtypes = (w.HANDLE, ctypes.c_void_p, w.LPWSTR, w.DWORD); k.GetCurrentProcess.restype = w.HANDLE
        r = R(); addr = 0; out = collections.Counter(); big = []
        while k.VirtualQuery(addr, ctypes.byref(r), ctypes.sizeof(r)):
            if r.state == 0x1000:
                out[{0x20000: "private", 0x40000: "mapped", 0x1000000: "image"}.get(r.type, "?")] += r.size
                if r.size > 1 << 28:
                    b = ctypes.create_unicode_buffer(400); ps.GetMappedFileNameW(k.GetCurrentProcess(), r.base, b, 400); big.append([round(r.size / 2**30, 2), hex(r.type), b.value[-60:]])
            addr = (r.base or 0) + r.size
        return dict({x: round(v / 2**30, 2) for x, v in out.items()}, big=big[:20])
    def say(tag):
        m = P.memory_info(); v = psutil.virtual_memory()
        print("STAGE", json.dumps(dict(tag=tag, t=round(time.time() - t0, 1), rss=round(m.rss / 2**30, 2), peak=round(getattr(m, "peak_wset", 0) / 2**30, 2), private=round(getattr(m, "private", 0) / 2**30, 2), avail=round(v.available / 2**30, 2), total=round(v.total / 2**30, 2), ours=round((runtime.available_ram() or 0) / 2**30, 2), regions=regions())), flush=True)
    say("start")
    if hasattr(loader, "keep_tables_in_bf16"):
        real = runtime.release_checkpoint_pages
        def rel(m): say("before release"); n = real(m); print("RELEASED", round(n / 2**30, 2), flush=True); say("after release"); return n
        runtime.release_checkpoint_pages = rel
    m, tok = FastModel.from_pretrained(MODEL, max_seq_length=128, load_in_4bit=True); say("loaded")
    c = collections.Counter(); 
    for x in list(m.parameters()) + list(m.buffers()): c[str(x.dtype)] += x.numel() * x.element_size()
    print("TENSORS", {k: round(v / 2**30, 2) for k, v in c.items()}, flush=True)
    m = FastModel.get_peft_model(m, r=16, lora_alpha=16, finetune_vision_layers=False, target_modules=["q_proj", "v_proj"]); say("peft")
    time.sleep(12); say("12 s later"); runtime.release_checkpoint_pages(m); 
    if sys.platform == "win32":
        import ctypes; k = ctypes.WinDLL("kernel32"); k.GetCurrentProcess.restype = ctypes.c_void_p; k.SetProcessWorkingSetSize.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t)
        k.SetProcessWorkingSetSize(k.GetCurrentProcess(), ctypes.c_size_t(-1).value, ctypes.c_size_t(-1).value); say("working set emptied"); time.sleep(5); say("5 s later")
if a.child: child(); sys.exit(0)
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "psutil", "bitsandbytes", "gguf"])
from cput_bench import cpu_info, overlay
print("CPU", json.dumps(cpu_info()), flush=True); root = os.path.abspath("cput_diag"); os.makedirs(root, exist_ok=True); res = {}
for n in ("none", "ple"):
    e = {k: v for k, v in os.environ.items() if not k.startswith("UNSLOTH_")}; e.update(PYTHONUTF8="1", UNSLOTH_CPU_LOAD_IN_4BIT="1", UNSLOTH_CPU_BF16="0", PYTHONPATH=overlay([n], root))
    q = subprocess.run([sys.executable, os.path.abspath(__file__), "--child", n, "--out", a.out], env=e, cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    L = [l for l in q.stdout.splitlines() if l.startswith(("STAGE", "TENSORS", "RELEASED"))]; res[n] = L; print("==", n, q.returncode, *L, sep="\n", flush=True)
    if q.returncode: print(q.stdout[-3000:], flush=True)
json.dump({"job": "cput_memdiag", "passed": True, "res": res}, open(a.out, "w"))
