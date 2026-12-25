# hook of cput_bench: disk reads caused by page faults per step (system wide), and which memory of this process is still in RAM
import ctypes, os, sys, torch, psutil
from transformers import TrainerCallback
R["io"] = []; R["resident"] = {}
def counters():
    if os.name != "nt":
        v = dict(l.split() for l in open("/proc/vmstat")); return int(v.get("pswpin", 0)), int(v.get("pswpout", 0))
    buf = (ctypes.c_uint32 * 512)(); n = ctypes.c_uint32(0)
    ctypes.windll.ntdll.NtQuerySystemInformation(2, buf, ctypes.sizeof(buf), ctypes.byref(n))
    return int(buf[8 + 12]), int(buf[8 + 16])  # PageReadCount, DirtyPagesWriteCount
def resident(ts):
    if os.name != "nt": return None
    class E(ctypes.Structure): _fields_ = [("a", ctypes.c_void_p), ("f", ctypes.c_size_t)]
    k = ctypes.windll.kernel32; k.GetCurrentProcess.restype = ctypes.c_void_p; h = ctypes.c_void_p(k.GetCurrentProcess()); hit = tot = 0
    for t in ts:
        b, n = t.data_ptr() & ~4095, t.numel() * t.element_size(); m = max(1, n // 65536); arr = (E * m)()
        for i in range(m): arr[i].a = b + i * 65536
        k.K32QueryWorkingSetEx(h, arr, ctypes.c_uint32(ctypes.sizeof(arr))); hit += sum(e.f & 1 for e in arr); tot += m
    return [round(hit / max(1, tot), 3), round(tot * 65536 / 1024 ** 3, 2)]
last = [counters()]
def snap():
    packed = [q.data for n, q in model.named_parameters() if n.endswith("weight_packed") or type(q).__name__ == "Params4bit"]
    kept = [f._unsloth_kept_weight[2] for m in model.modules() if (f := m.__dict__.get("forward")) is not None and getattr(f, "_unsloth_kept_weight", None) and f._unsloth_kept_weight[2] is not None]
    rest = [q.data for n, q in model.named_parameters() if not (n.endswith("weight_packed") or type(q).__name__ == "Params4bit")]
    return dict(packed=resident(packed), kept=resident(kept), other=resident(rest), kept_n=len(kept), ws=round(psutil.Process().memory_info().rss / 1024 ** 3, 2),
                swap=round(psutil.swap_memory().used / 1024 ** 3, 2), free=round(psutil.virtual_memory().available / 1024 ** 3, 2))
class IO(TrainerCallback):
    def on_step_end(s, args, state, control, **k):
        c = counters(); R["io"].append([x - y for x, y in zip(c, last[0])]); last[0] = c; R["resident"][state.global_step] = snap(); last[0] = counters()
trainer.add_callback(IO())
