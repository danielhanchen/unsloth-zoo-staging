"""Which torch CPU calls die with an illegal instruction on this machine: every call runs in its own process."""
import argparse, json, os, platform, subprocess, sys
p = argparse.ArgumentParser(); p.add_argument("--out", required=True); p.add_argument("--tiny", action="store_true"); p.add_argument("--torches", default=""); p.add_argument("--skip", default=""); p.add_argument("--only-avx2", action="store_true")
a = p.parse_args(); a.out = os.path.abspath(a.out); sys.stdout.reconfigure(encoding="utf-8", errors="replace")
PRE = r'''
import os, sys
if sys.platform == "win32":
    import ctypes; from ctypes import wintypes as w
    class REC(ctypes.Structure): pass
    REC._fields_ = [("code", w.DWORD), ("flags", w.DWORD), ("rec", ctypes.c_void_p), ("addr", ctypes.c_void_p), ("n", w.DWORD), ("info", ctypes.c_void_p * 15)]
    class PTR(ctypes.Structure): _fields_ = [("rec", ctypes.POINTER(REC)), ("ctx", ctypes.c_void_p)]
    k = ctypes.WinDLL("kernel32"); seen = []
    def veh(q):
        r = q.contents.rec.contents
        if r.code == 0xC000001D and not seen:
            seen.append(1); h = ctypes.c_void_p(); k.GetModuleHandleExW(6, ctypes.c_void_p(r.addr), ctypes.byref(h))
            buf = ctypes.create_unicode_buffer(300); k.GetModuleFileNameW(h, buf, 300) if h.value else None
            print("FAULT", os.path.basename(buf.value) or "JIT code", hex(r.addr - (h.value or 0)), ctypes.string_at(r.addr, 16).hex(), flush = True)
        return 0
    cb = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.POINTER(PTR))(veh); k.AddVectoredExceptionHandler.argtypes = [ctypes.c_ulong, ctypes.c_void_p]; k.AddVectoredExceptionHandler(1, ctypes.cast(cb, ctypes.c_void_p))
import torch, torch.nn.functional as F
torch.manual_seed(0); bf, fp = torch.bfloat16, torch.float16
def r(*s, d = bf): return torch.randn(*s).to(d)
'''
OPS = {
 "bf16 mm 2x2": "r(2,2) @ r(2,2)", "bf16 mm 8x8": "r(8,8) @ r(8,8)", "bf16 mm 16x16": "r(16,16) @ r(16,16)", "bf16 mm 64x64": "r(64,64) @ r(64,64)", "bf16 mm 512": "r(512,512) @ r(512,512)",
 "bf16 mm 512, 1 thread": "torch.set_num_threads(1); r(512,512) @ r(512,512)", "bf16 mm 4x1024x3072": "r(4,1024) @ r(1024,3072)", "bf16 mm r16 (512x16x1024)": "r(512,16) @ r(16,1024)", "bf16 mm, W.T": "r(512,512) @ r(512,512).t()",
 "bf16 mv": "r(512,512) @ r(512)", "bf16 dot": "torch.dot(r(512), r(512))", "bf16 bmm small": "torch.bmm(r(4,8,8), r(4,8,8))", "bf16 bmm": "torch.bmm(r(4,128,128), r(4,128,128))", "bf16 baddbmm": "torch.baddbmm(r(4,128,128), r(4,128,128), r(4,128,128))",
 "bf16 addmm": "torch.addmm(r(512,512), r(512,512), r(512,512))", "bf16 F.linear": "F.linear(r(2,64,512), r(1024,512))", "bf16 mm grad": "x = r(64,512).requires_grad_(); (x @ r(512,512)).sum().backward()",
 "autocast bf16 mm 512": "\nwith torch.autocast('cpu', dtype = bf): r(512,512,d=torch.float32) @ r(512,512,d=torch.float32)", "bf16 einsum": "torch.einsum('ij,jk->ik', r(64,64), r(64,64))",
 "bf16 sdpa": "F.scaled_dot_product_attention(r(1,4,64,32), r(1,4,64,32), r(1,4,64,32), is_causal = True)", "bf16 sdpa backward": "q = r(1,4,64,32).requires_grad_(); F.scaled_dot_product_attention(q, q, q, is_causal = True).sum().backward()",
 "bf16 conv1d": "F.conv1d(r(1,64,128), r(64,64,3))", "bf16 conv1d depthwise": "F.conv1d(r(1,64,128), r(64,1,3), groups = 64)", "bf16 conv2d": "F.conv2d(r(1,3,64,64), r(16,3,3,3))",
 "bf16 softmax": "r(64,512).softmax(-1)", "bf16 layer_norm": "F.layer_norm(r(64,512), (512,))", "bf16 gelu silu tanh exp": "x = r(64,512); F.gelu(x); F.silu(x); x.tanh(); x.exp()", "bf16 mul add sum": "x = r(64,512); (x * x + x).sum()", "bf16 cast": "r(1<<20).float()", "bf16 embedding": "F.embedding(torch.arange(64), r(64,512))",
 "bf16 norm": "r(64,512).norm(dim = 1); r(64,512).pow(2).mean(-1)", "bf16 cumsum topk sort": "x = r(64,512); x.cumsum(-1); x.topk(4); x.sort()", "bf16 cdist": "r(8,8).matmul(r(8,8))",
 "fp16 mm 512": "r(512,512,d=fp) @ r(512,512,d=fp)", "fp16 mm 16": "r(16,16,d=fp) @ r(16,16,d=fp)", "fp16 mv": "r(512,512,d=fp) @ r(512,d=fp)", "fp16 sdpa": "F.scaled_dot_product_attention(r(1,4,64,32,d=fp), r(1,4,64,32,d=fp), r(1,4,64,32,d=fp))",
 "fp32 mm 512": "r(512,512,d=torch.float32) @ r(512,512,d=torch.float32)", "bf16 fused adamw": "p = torch.nn.Parameter(r(64,512)); p.grad = r(64,512); torch.optim.AdamW([p], fused = True).step()",
 "bf16 svd via fp32": "torch.linalg.svd(r(64,64).float())", "bf16 lstm": "torch.nn.LSTM(32, 32).to(bf)(r(8,2,32))",
}
ENVS = {"": {}, "ONEDNN_MAX_CPU_ISA=AVX2": {"ONEDNN_MAX_CPU_ISA": "AVX2"}, "ONEDNN_MAX_CPU_ISA=AVX": {"ONEDNN_MAX_CPU_ISA": "AVX"}, "mkldnn off": {"CPUT_NOMKL": "1"}, "ATEN_CPU_CAPABILITY=default": {"ATEN_CPU_CAPABILITY": "default"}, "MKL_ENABLE_INSTRUCTIONS=AVX2": {"MKL_ENABLE_INSTRUCTIONS": "AVX2"}}
def child(py, code, env=None, verbose=False):
    e = {**os.environ, **(env or {})}
    if verbose: e["ONEDNN_VERBOSE"] = "2"
    pre = PRE + ("torch.backends.mkldnn.flags(enabled = False).__enter__()\n" if "CPUT_NOMKL" in e else "")
    q = subprocess.run([py, "-c", pre + "\n" + code + "\nprint('DONE')"], env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    f = [l for l in q.stdout.splitlines() if l.startswith("FAULT")]
    return dict(rc=q.returncode & 0xFFFFFFFF, ok="DONE" in q.stdout, fault=f[0] if f else "", tail="" if "DONE" in q.stdout else q.stdout[-300:], dnn=[l[:230] for l in q.stdout.splitlines() if "onednn_verbose" in l][-3:] if verbose else [])
R = {"job": "cput_sigill", "passed": True, "system": platform.platform(), "torch": {}}
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cput_bench import cpu_info
R["cpu"] = cpu_info(); print("CPU", json.dumps(R["cpu"]), flush=True)
R["avx512"] = subprocess.run([sys.executable, "-c", "import torch; print(torch.backends.cpu.get_cpu_capability())"], stdout=subprocess.PIPE, text=True).stdout.strip()
known = [x for x in a.skip.split(",") if x and x in json.dumps(R["cpu"])]
if known:
    print("this CPU was tested already", known, flush=True); json.dump(R, open(a.out, "w")); sys.exit(0)
if a.only_avx2 and "AVX512" in R["avx512"]:
    print("AVX512 machine, nothing to do", flush=True); json.dump(R, open(a.out, "w")); sys.exit(0)
pys = {"runner": sys.executable}
for v in [x for x in a.torches.split(",") if x]:
    d = os.path.abspath("sig_" + v); subprocess.run([sys.executable, "-m", "venv", d]); py = os.path.join(d, "Scripts/python.exe" if os.name == "nt" else "bin/python")
    if subprocess.run([py, "-m", "pip", "install", "-q", f"torch=={v}", "numpy", "--index-url", "https://download.pytorch.org/whl/cpu", "--extra-index-url", "https://pypi.org/simple"]).returncode == 0: pys[v] = py
for tag, py in pys.items():
    info = subprocess.run([py, "-c", "import torch, ctypes, sys; print(torch.__version__, torch.backends.cpu.get_cpu_capability(), torch.get_num_threads())\ntry:\n import numpy; print([k for k, v in __import__('numpy._core._multiarray_umath', fromlist = ['x']).__cpu_features__.items() if v])\nexcept Exception as e: print(e)\nprint([l for l in torch.__config__.show().splitlines() if 'MKL' in l or 'DNN' in l][:3])\nif sys.platform == 'win32':\n k = ctypes.WinDLL('kernel32'); k.GetEnabledXStateFeatures.restype = ctypes.c_uint64; print('XSTATE', hex(k.GetEnabledXStateFeatures()))\nfor n in ('amx_tile', 'avx512_bf16', 'avx512_vnni', 'amx_bf16', 'avx2', 'avx512'):\n f = getattr(torch.cpu, '_is_' + n + '_supported', None); print(n, f and f())"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True).stdout
    print("==", tag, info, flush=True); T = R["torch"][tag] = {"info": info, "ops": {}, "envs": {}}
    for n, c in OPS.items():
        d = T["ops"][n] = child(py, c); d["dnn"] = child(py, c, verbose=True)["dnn"] if not d["ok"] else []
        print(f"{'ok   ' if d['ok'] else 'CRASH' if d['rc'] in (0xC000001D, 132, 0xFFFFFFFC) else 'FAIL '} {n:32s} {d['rc']:#x} {d['fault']} {d['tail'][-160:]!r} {d['dnn'][-1:]}", flush=True)
    for e, env in ENVS.items():
        d = T["envs"][e] = {n: child(py, OPS[n], env)["rc"] for n in ("bf16 mm 512", "bf16 mm 16x16", "autocast bf16 mm 512", "bf16 sdpa", "bf16 mm 4x1024x3072", "fp16 mm 512")}
        print("env", e or "none", {k: hex(v) for k, v in d.items()}, flush=True)
    json.dump(R, open(a.out, "w"), indent=1)
json.dump(R, open(a.out, "w"), indent=1)
