"""CPU training profile / A/B on one runner: every arm is one finetune (or the micro bench) in its own process.

  python jobs/cput_bench.py --arms "NAME|ENV=V,ENV=V|child args;NAME|..." --out x.json [--deps "pip args"] [--budget-min 50]
Arm env PATCH=a+b puts copies of unsloth / unsloth_zoo with cput_patch_a.py, cput_patch_b.py applied first on the path.
"""
import base64, collections, glob, importlib.util, json, os, platform, shutil, statistics, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
WIN = sys.platform == "win32"


def cpu_info():
    out = {"system": platform.platform(), "machine": platform.machine(), "cpus": os.cpu_count()}
    try:
        if WIN:
            q = "Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors,MaxClockSpeed,L3CacheSize | ConvertTo-Json"
            out["cpu"] = json.loads(subprocess.check_output(["powershell", "-NoProfile", "-Command", q], text=True))
        else:
            t = subprocess.check_output(["lscpu"], text=True, env={**os.environ, "LC_ALL": "C"})
            d = dict((a.strip(), b.strip()) for a, _, b in (l.partition(":") for l in t.splitlines()))
            out["cpu"] = {k: d.get(k) for k in ("Model name", "Thread(s) per core", "Core(s) per socket", "L2 cache", "L3 cache", "CPU family", "Model")}
            f = d.get("Flags", "").split()
            out["isa"] = [x for x in f if x.startswith(("avx", "amx", "fma", "i8mm", "bf16", "asimddp", "sve"))]
    except Exception as e:
        out["cpu_error"] = repr(e)
    return out


def rss_gb():
    if WIN:
        import psutil
        return psutil.Process().memory_info().peak_wset / 1e9
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e9 if sys.platform == "darwin" else 1e6)


# ---------------------------------------------------------------- parent
def overlay(names, root):
    dst = os.path.join(root, "tree_" + "_".join(names))
    if os.path.isdir(dst):
        return dst
    os.makedirs(dst)
    for pkg in ("unsloth", "unsloth_zoo"):
        src = os.path.dirname(importlib.util.find_spec(pkg).origin)
        shutil.copytree(src, os.path.join(dst, pkg), ignore=shutil.ignore_patterns("__pycache__"))
        down = os.path.join(os.path.dirname(src), pkg + "_downloads")
        if os.path.isdir(down):
            shutil.copytree(down, os.path.join(dst, pkg + "_downloads"))
    subprocess.check_call(["git", "init", "-q", dst])
    for n in names:
        if n == "none":
            continue
        ns = {}
        exec(open(os.path.join(HERE, f"cput_patch_{n}.py")).read(), ns)
        p = os.path.join(dst, n + ".patch")
        open(p, "wb").write(base64.b64decode(ns["PATCH"]))
        subprocess.check_call(["git", "apply", "--whitespace=nowarn", "--exclude=tests/*", p], cwd=dst)
        print("applied", n, subprocess.check_output(["git", "apply", "--numstat", p], cwd=dst, text=True))
    return dst


def parent(a):
    t0 = time.time()
    if a.deps:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *a.deps.split()])
    root = os.path.abspath("cput_work"); os.makedirs(root, exist_ok=True)
    info = cpu_info(); print("CPU", json.dumps(info), flush=True)
    res = {"job": "cput_bench", "info": info, "arms": {}, "passed": True}
    for spec in [s for s in a.arms.split(";") if s.strip()]:
        name, env, args = (spec.split("|") + ["", ""])[:3]
        name = name.strip()
        if name.startswith("only"):  # only7763|| : the rest of the arms runs on that processor alone
            if name[4:] not in json.dumps(info): print("other CPU, nothing to do", flush=True); break
            continue
        if time.time() - t0 > a.budget_min * 60:
            res["arms"][name] = {"skipped": "time budget"}; print(name, "SKIPPED, time budget", flush=True); continue
        e = {k: v for k, v in os.environ.items() if not k.startswith("UNSLOTH_")}; e.setdefault("PYTHONUTF8", "1"); e["TOKENIZERS_PARALLELISM"] = "false"
        kv = dict(x.split("=", 1) for x in env.split(",") if "=" in x)
        patch = kv.pop("PATCH", None); e.update(kv)
        e["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(root, "ind_" + (patch or "base") + "_" + kv.get("CACHE", "x"))
        if patch:
            e["PYTHONPATH"] = overlay(patch.split("+"), root); e["CPUT_TREE"] = e["PYTHONPATH"]
        out = os.path.join(root, name + ".json")
        t = time.time()
        ballast = kv.get("BALLAST_GB")
        if kv.get("FREE_GB"):  # leaves this much RAM free
            import psutil
            ballast = str(psutil.virtual_memory().available / 2 ** 30 - float(kv["FREE_GB"]))
        if ballast:  # stands in for a machine with less RAM: another process holds and keeps touching this much
            hold = subprocess.Popen([sys.executable, "-c", "import sys,time\nb=bytearray(int(float(sys.argv[1])*2**30))\nn=0\nwhile 1:\n for i in range(0,len(b),4096): b[i]=n&255\n n+=1; print('ready',flush=True); time.sleep(5)", ballast], stdout=subprocess.PIPE)
            hold.stdout.readline(); time.sleep(2)
            import psutil; free_after = round(psutil.virtual_memory().available / 2 ** 30, 2); print("held", ballast, "free now", free_after, flush=True)
        # Not from the checkout: an `unsloth/` folder in the cwd would win over the overlay.
        limit = []
        if kv.get("CGROUP_GB"):  # a hard limit without swap: a process that needs more is ended
            limit = ["systemd-run", "--user", "--scope", "-q", "-p", f"MemoryMax={kv['CGROUP_GB']}G", "-p", "MemorySwapMax=0"]
        r = subprocess.run([*limit, sys.executable, os.path.abspath(__file__), "--child", "--out", out, *args.split()], env=e, cwd=root,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        if ballast: hold.kill(); hold.wait(); time.sleep(3)  # its RAM is free again before the next arm is measured
        ok = os.path.isfile(out)
        d = json.load(open(out)) if ok else {"failed": r.stdout[-6000:]}
        if ballast: d["free_at_start_gb"] = free_after
        d["rc"], d["env"], d["proc_s"] = r.returncode, kv, round(time.time() - t, 1)
        d["notes"] = [l[:300] for l in r.stdout.splitlines() if "Unsloth" in l][:25]
        res["arms"][name] = d
        if not ok:
            res["passed"] = False; print(name, "FAILED\n", r.stdout[-6000:], flush=True)
        else:
            print(name, json.dumps({k: d.get(k) for k in ("step_med", "load_s", "peak_rss_gb", "threads", "autocast", "losses", "proc_s")}), flush=True)
            if d.get("cats"): print("   cats", json.dumps(d["cats"]), "GFLOPS", json.dumps(d["mm_gflops"]), "gen", d.get("generate"), flush=True)
            if d.get("micro"): print("\n".join("   " + json.dumps(m) for m in d["micro"]), flush=True)
        json.dump(res, open(a.out, "w"), default=str)
    json.dump(res, open(a.out, "w"), default=str)
    return 0


# ---------------------------------------------------------------- micro bench
def micro(a):
    import torch
    R = {"torch": torch.__version__, "cap": torch.backends.cpu.get_cpu_capability(), "micro": [], "blas": torch.__config__.show()[:1500]}
    logical = os.cpu_count(); phys = max(1, logical // 2)
    def t(f, sec=0.5):
        f(); f(); best = 1e9; s = time.perf_counter(); n = 0
        while time.perf_counter() - s < sec or n < 3:
            q = time.perf_counter(); f(); best = min(best, time.perf_counter() - q); n += 1
        return best
    def rec(what, M, K, N, thr, f):
        try:
            s = t(f); R["micro"].append(dict(what=what, M=M, K=K, N=N, thr=thr, ms=round(s * 1e3, 3), gflops=round(2 * M * K * N / s / 1e9, 1)))
        except Exception as e:
            R["micro"].append(dict(what=what, M=M, K=K, N=N, thr=thr, err=repr(e)[:160]))
    torch.manual_seed(0)
    engines = [q for q in torch.backends.quantized.supported_engines if q != "none"]
    R["engines"] = engines
    for thr in sorted({1, phys, logical}):
        torch.set_num_threads(thr)
        for M, K, N in ((1024, 1024, 3072), (256, 1024, 3072), (1024, 2048, 2048), (4, 1024, 3072), (1, 1024, 3072), (1024, 1024, 16), (1024, 16, 1024)):
            x, w = torch.randn(M, K), torch.randn(N, K) * 0.02
            wt = w.t().contiguous()
            with torch.no_grad():
                rec("fp32 mm W^T view", M, K, N, thr, lambda: torch.mm(x, w.t()))
                if thr == phys: rec("fp32 mm W^T contiguous", M, K, N, thr, lambda: torch.mm(x, wt))
                xb, wb = x.bfloat16(), w.bfloat16()
                if thr != 1: rec("bf16 mm", M, K, N, thr, lambda: torch.mm(xb, wb.t()))
                if min(M, K, N) > 16 or M <= 4:
                    rec("bf16 weight upcast + fp32 mm", M, K, N, thr, lambda: torch.mm(x, wb.float().t()))
                    try:
                        wp = torch._C._nn.mkldnn_reorder_linear_weight(w.to_mkldnn()) if torch.backends.mkldnn.is_available() else None
                    except Exception as e:
                        wp = None
                    if wp is not None: rec("fp32 oneDNN prepacked", M, K, N, thr, lambda: torch.ops.mkldnn._linear_pointwise(x, wp, None, "none", [], ""))
                    q = torch.quantize_per_channel(w, w.abs().amax(1).clamp_min(1e-9).double() / 127, torch.zeros(N, dtype=torch.long), 0, torch.qint8)
                    for eng in engines:
                        for rr in ((True, False) if eng in ("fbgemm", "x86") else (False,)):
                            try:
                                torch.backends.quantized.engine = eng
                                pk = torch.ops.quantized.linear_prepack(q, None)
                                y = torch.ops.quantized.linear_dynamic(x, pk, rr); ref = torch.mm(x, w.t())
                                err = float((y - ref).norm() / ref.norm())
                            except Exception as e:
                                R["micro"].append(dict(what=f"int8 dyn {eng}", err=repr(e)[:160])); continue
                            rec(f"int8 dyn {eng} rr={rr} err={err:.4f}", M, K, N, thr, lambda: torch.ops.quantized.linear_dynamic(x, pk, rr))
                    if M <= 256:
                        sc = (w.abs().amax(1) / 127).clamp_min(1e-9); wi = torch.round(w / sc[:, None]).to(torch.int8)
                        rec("_weight_int8pack_mm fp32", M, K, N, thr, lambda: torch._weight_int8pack_mm(x, wi, sc))
                        if thr != 1: rec("_weight_int8pack_mm bf16", M, K, N, thr, lambda: torch._weight_int8pack_mm(xb, wi, sc.bfloat16()))
                    try:
                        w4 = torch._convert_weight_to_int4pack_for_cpu(torch.randint(0, 16, (N, K), dtype=torch.int32), 1)
                        qp = torch.rand(N, K // 32, 2)
                        rec("_weight_int4pack_mm fp32", M, K, N, thr, lambda: torch._weight_int4pack_mm_for_cpu(x, w4, 32, qp))
                    except Exception as e:
                        R["micro"].append(dict(what="int4pack", err=repr(e)[:160]))
    json.dump(R, open(a.out, "w"), default=str)


# ---------------------------------------------------------------- child: one finetune
def mm_shape(name, sh):
    """(M, K, N) of a matmul op from its input shapes, or None."""
    try:
        if name in ("aten::mm", "aten::_mkldnn_linear", "aten::mkldnn_linear", "aten::_mkl_linear"):
            x, w = sh[0], sh[1]
        elif name in ("aten::addmm", "aten::addmm_"):
            x, w = sh[1], sh[2]
        elif name in ("aten::bmm",):
            return sh[0][0] * sh[0][1], sh[0][2], sh[1][2]
        elif name in ("aten::mv", "aten::addmv_"):
            x, w = sh[-2], sh[-1]; return x[0], x[1], 1
        else:
            return None
        K = x[-1]; M = 1
        for q in x[:-1]: M *= q
        return M, K, (w[1] if name in ("aten::mm", "aten::addmm", "aten::addmm_") else w[0])
    except Exception:
        return None


def summarise(prof, steps_wall, vocab, rank):
    ev = [e for e in prof.events()]
    cats, flop, mmt, top = collections.Counter(), collections.Counter(), collections.Counter(), collections.defaultdict(lambda: [0.0, 0])
    total = 0.0; roots = 0.0
    for e in ev:
        s = e.self_cpu_time_total / 1e6
        chain = []; p = e
        while p is not None: chain.append(p.name); p = p.cpu_parent
        if e.name.startswith("ProfilerStep"): continue
        total += s
        txt = "\n".join(chain); n = e.name
        k = mm_shape(n, e.input_shapes or [])
        if "Optimizer.step" in txt or "_fused_adam" in txt: c = "optimizer"
        elif "CrossEntropy" in txt or "ChunkedLogProb" in txt: c = "head + loss: mm" if k else "head + loss: rest"
        elif "scaled_dot_product" in txt or "ScaledDotProduct" in txt: c = "attention kernel"
        elif k and vocab in k: c = "head + loss: mm"
        elif k and rank in k: c = "lora mm"
        elif k: c = "base mm"
        elif "gguf" in txt.lower() or "GGUF" in txt: c = "gguf decode"
        elif n in ("aten::copy_", "aten::to", "aten::_to_copy", "aten::contiguous", "aten::clone"): c = "copies / casts"
        elif "norm" in txt.lower() and "clip" in txt.lower(): c = "clip"
        elif "bnb" in txt.lower() or "4bit" in txt.lower(): c = "bnb"
        elif "embedding" in n: c = "embedding"
        elif n in ("aten::silu", "aten::gelu", "aten::silu_backward", "aten::gelu_backward", "aten::mul", "aten::mul_", "aten::add", "aten::add_", "aten::sub", "aten::neg", "aten::pow", "aten::mean", "aten::rsqrt", "aten::sum", "aten::rms_norm", "aten::cat", "aten::div"): c = "elementwise (norm, act, rope, add)"
        else: c = "other"
        if "CPUT_GENERATE" in txt: c = "decode: " + c
        cats[c] += s
        if k: mmt[c] += s; flop[c] += 2.0 * k[0] * k[1] * k[2]
        q = top[(n, str(e.input_shapes)[:140], c)]; q[0] += s; q[1] += 1
    tot = sum(steps_wall)
    return dict(cats={k: round(100 * v / tot, 1) for k, v in cats.most_common()} | {"python / untraced": round(100 * (tot - total) / tot, 1)},
                mm_gflops={k: round(flop[k] / mmt[k] / 1e9, 1) for k in flop if mmt[k] > 0}, mm_tflop_step={k: round(flop[k] / 1e12 / len(steps_wall), 3) for k in flop},
                profile_wall=steps_wall, top=[(k[0], k[1], k[2], round(100 * v[0] / tot, 2), v[1]) for k, v in sorted(top.items(), key=lambda x: -x[1][0])[:70]])


def child(argv):
    T0 = time.perf_counter()
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--child", action="store_true"); p.add_argument("--out"); p.add_argument("--micro", action="store_true")
    p.add_argument("--model", default="unsloth/Qwen3-0.6B"); p.add_argument("--gguf", default=""); p.add_argument("--bits", type=int, default=16)
    p.add_argument("--packed", type=int, default=1); p.add_argument("--dtype", default="auto"); p.add_argument("--task", default="sft")
    p.add_argument("--steps", type=int, default=6); p.add_argument("--ga", type=int, default=1); p.add_argument("--bs", type=int, default=2)
    p.add_argument("--seq", type=int, default=512); p.add_argument("--optim", default=""); p.add_argument("--gc", default="default")
    p.add_argument("--rank", type=int, default=16); p.add_argument("--full", action="store_true"); p.add_argument("--profile", action="store_true")
    p.add_argument("--full-len", action="store_true"); p.add_argument("--new", type=int, default=64); p.add_argument("--hook", default="")
    a = p.parse_args(argv)
    if a.micro and a.hook:
        R = {}; exec(open(os.path.join(HERE, a.hook + ".py")).read(), {"R": R}); json.dump(R, open(a.out, "w"), default=str); return 0
    if a.micro: return micro(a)
    R = {"args": vars(a)}
    import unsloth, unsloth_zoo, psutil
    from unsloth import FastLanguageModel, FastModel
    import torch, transformers, trl, peft, inspect, hashlib
    assert unsloth._IS_CPU_BACKEND, "not the CPU route"
    R["files"] = [unsloth.__file__, unsloth_zoo.__file__]
    if os.environ.get("CPUT_TREE"): assert all(f.startswith(os.environ["CPUT_TREE"]) for f in R["files"]), R["files"]
    R["versions"] = dict(python=sys.version.split()[0], torch=torch.__version__, transformers=transformers.__version__, trl=trl.__version__, peft=peft.__version__)
    from unsloth_zoo.cpu import runtime as _r0, dense_decode as _d0
    if os.environ.get("TOTAL_GB") and hasattr(_r0, "_usable_ram"): _r0._usable_ram = lambda: int(float(os.environ["TOTAL_GB"]) * 2 ** 30)
    if hasattr(_r0, "copy_ram_reserve"): R["reserve_gb"] = round(_r0.copy_ram_reserve() / 2 ** 30, 2)
    if hasattr(_r0, "_trim_reused_heap"):
        _trim0 = _r0._trim_reused_heap
        def _timed():
            t = time.perf_counter(); r = _trim0(); R.setdefault("trims", []).append((round(time.perf_counter() - t, 3), r)); return r
        _r0._trim_reused_heap = _timed
    if hasattr(_r0, "kept_beside_steps"):
        _kb = _r0.kept_beside_steps; _w0 = _kb._watch_if_tight
        if os.environ.get("NOTRIM") == "all": _r0._trim_reused_heap = lambda: False
        if os.environ.get("NOTRIM") == "roll":
            def _wt(every=0.05):
                t = _r0._trim_reused_heap
                if every > 0.1: _r0._trim_reused_heap = lambda: False
                try: return _w0(every)
                finally: _r0._trim_reused_heap = t
            _kb._watch_if_tight = _wt
        if os.environ.get("SLOWWATCH"): _kb._watch_if_tight = lambda every=0.05: _w0(3.0)
    if os.environ.get("STEP_LEAVES_GB") and hasattr(_r0, "_step_leaves"): _r0._step_leaves = lambda: int(float(os.environ["STEP_LEAVES_GB"]) * 2 ** 30)
    if os.environ.get("DBG_NOTE") and hasattr(_r0, "kept_beside_steps"):
        def _stat():
            b = "/sys/fs/cgroup" + open("/proc/self/cgroup").read().strip().split("::")[-1]
            try: m = dict(l.split() for l in open(b + "/memory.stat")); return {k: round(int(m[k]) / 2 ** 30, 2) for k in ("anon", "inactive_file", "active_file", "file_mapped")}
            except Exception as e: return repr(e)[:60]
        _k0, _n0, _s0 = _r0.kept_beside_steps, _r0.kept_beside_steps.note, _r0.kept_beside_steps.shrink
        def _note(low): _n0(low); print("NOTE low", round(low / 2 ** 30, 2), "now", round(_r0.available_ram() / 2 ** 30, 2), _stat(), flush=True)
        def _shrink(m, d):
            b = _k0.low; _s0(m, d); print("SHRINK", b and round(b / 2 ** 30, 2), "->", _k0.low and round(_k0.low / 2 ** 30, 2), "now", round(_r0.available_ram() / 2 ** 30, 2), _stat(), flush=True)
        _k0.note, _k0.shrink = _note, _shrink
        from unsloth_zoo.cpu import fp16_decode as _f6, dense_decode as _dd0
        _tr = _dd0._temporary_room
        def _temp(found): r = _tr(found); print("TEMPROOM", round(r / 2 ** 30, 2), "wanted", round(4 * _dd0._numel([f for f in found if f[0] not in _dd0._KEPT and f[1] != "head"]) / 2 ** 30, 2), "heads", [f[1] for f in found if f[1] == "head"], flush=True); return r
        _dd0._temporary_room = _temp
        _e0 = _k0.end_rollout
        def _end():
            m = R.get("_model"); print("ENDROLL f6", [(type(k).__name__, tuple(k.weight.shape), v[1] is not None) for k, v in _f6._PACKS.items()], "kept", len(_dd0._KEPT), _stat(), flush=True); _e0(); print("AFTERROLL", _stat(), "free", round(_r0.available_ram() / 2 ** 30, 2), flush=True)
        _k0.end_rollout = _end
        import torch.nn.functional as _F
        _l0 = _F.linear; _seen = {}
        def _lin(x, w, b=None):
            k = (tuple(w.shape), str(w.dtype), str(x.dtype))
            if w.numel() > 1e8 and k not in _seen: _seen[k] = 1; import traceback; print("BIGLINEAR", k, [f"{f.filename.split('/')[-1]}:{f.lineno}" for f in traceback.extract_stack()[-6:-1]], _stat(), flush=True)
            return _l0(x, w, b)
        _F.linear = _lin
        def _samples():
            last = None
            while True:
                m = _stat(); k = (m.get("anon"), m.get("inactive_file")) if isinstance(m, dict) else m
                if k != last: print("ANON", round(time.perf_counter() - T0, 1), k, flush=True); last = k
                time.sleep(0.1)
        import threading as _th; _th.Thread(target=_samples, daemon=True).start()
    try:
        from unsloth_zoo.cpu import kept_weights as _kw0
        _ge = _kw0._Room._gains_enough
        def _seen_gain(self, module, dtype):
            import torch as _t; T = []; L = [r() for r in self.nf4]; S = L[::max(1, len(L) // 8)]
            q = time.perf_counter(); r = _ge(self, module, dtype); took = time.perf_counter() - q
            with _t.no_grad():
                for _ in range(4):
                    q = time.perf_counter(); [_kw0._decode(l, "bnb", dtype) for l in S]; T.append((time.perf_counter() - q) * _kw0._weights(L) / _kw0._weights(S))
            uses = (self.seen[module] - 1) / (self.step - 1) + 1
            R["nf4_gain"] = dict(keep=r, took_s=round(took, 3), share=[round(uses * t / self.step_s, 3) for t in T], uses=uses, step_s=round(self.step_s, 2)); return r
        _kw0._Room._gains_enough = _seen_gain
    except AttributeError: pass
    if os.environ.get("NOHEAD"): _d0._dense_head = lambda model: []
    from datasets import Dataset, load_dataset
    from transformers import TrainerCallback
    R["import_s"] = time.perf_counter() - T0
    kw = {} if a.dtype == "auto" else {"dtype": getattr(torch, a.dtype)}
    if a.gguf: kw.update(gguf_file=a.gguf); kw.update({"gguf_packed": True} if a.packed else {"gguf_packed": False})
    if a.model.startswith("local:"):  # a plain folder, shared by the arms of a job
        from huggingface_hub import snapshot_download
        a.model = snapshot_download(a.model[6:], local_dir=os.path.abspath(os.path.join("models", a.model.split("/")[-1])))
    big = "gemma-4" in a.model.lower() or "gemma-3n" in a.model.lower()
    F = FastModel if big else FastLanguageModel
    model, tok = F.from_pretrained(a.model, max_seq_length=a.seq, load_in_4bit=a.bits == 4, full_finetuning=a.full, **kw)
    R["from_pretrained_s"] = time.perf_counter() - T0 - R["import_s"]
    tok = getattr(tok, "tokenizer", tok)
    vocab = model.get_input_embeddings().weight.shape[0]
    if not a.full:
        model = F.get_peft_model(model, r=a.rank, lora_alpha=a.rank, random_state=3407, use_gradient_checkpointing={"0": False, "1": True}.get(a.gc, "unsloth"),
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], **({"finetune_vision_layers": False} if big else {}))
    R["lora_s"] = time.perf_counter() - T0 - R["import_s"] - R["from_pretrained_s"]; R["load_s"] = time.perf_counter() - T0 - R["import_s"]; R["rss_loaded_gb"] = rss_gb()
    R["base_types"] = collections.Counter(f"{type(getattr(m, 'base_layer', m)).__name__}:{getattr(getattr(getattr(m, 'base_layer', m), 'weight', None), 'dtype', None)}" for n, m in model.named_modules() if n.endswith("_proj")).most_common(4)
    rows = load_dataset("yahma/alpaca-cleaned", split="train[:3000]")
    fmt = lambda r: f"### Instruction:\n{r['instruction']}\n{r['input']}\n### Response:\n"
    if a.task == "sft":        # full rows
        joined, cur = [], ""
        for r in rows:
            cur += fmt(r) + r["output"] + "\n\n"
            if len(cur) > a.seq * 7: joined.append(cur); cur = ""
            if len(joined) >= 200: break
        ds = Dataset.from_dict({"text": joined})
    elif a.task in ("packed", "short"): ds = Dataset.from_dict({"text": [fmt(r) + r["output"] for r in rows][:1500]})
    elif a.task in ("grpo", "rloo"): ds = Dataset.from_dict({"prompt": [fmt(r) for r in rows][:400]})
    else: ds = Dataset.from_dict({"prompt": [fmt(r) for r in rows][:400], "chosen": [r["output"] for r in rows][:400], "rejected": [rows[i + 1]["output"] for i in range(400)]})
    C, Tr = {"dpo": ("DPOConfig", "DPOTrainer"), "grpo": ("GRPOConfig", "GRPOTrainer"), "rloo": ("RLOOConfig", "RLOOTrainer")}.get(a.task, ("SFTConfig", "SFTTrainer"))
    C, Tr = getattr(trl, C), getattr(trl, Tr)
    names = inspect.signature(C.__init__).parameters
    c = dict(output_dir="ck_" + os.path.basename(a.out), per_device_train_batch_size=a.bs, gradient_accumulation_steps=a.ga, max_steps=a.steps, learning_rate=2e-4,
             logging_steps=1, seed=3407, report_to="none", save_strategy="no", warmup_steps=2, weight_decay=0.01)
    if a.optim: c["optim"] = a.optim
    if a.task in ("grpo", "rloo"):
        c.update(num_generations=4, max_completion_length=a.new, per_device_train_batch_size=max(4, a.bs))
        if a.full_len: c["generation_kwargs"] = {"min_new_tokens": a.new}
    else: c["max_length" if "max_length" in names else "max_seq_length"] = a.seq
    if a.task == "packed": c["packing"] = True
    if a.task in ("sft", "packed", "short"): c["dataset_text_field"] = "text"
    prof = [None]; wall = []; P0 = a.steps - (1 if a.task == "grpo" else 2)
    class CB(TrainerCallback):
        t = []
        def on_step_begin(s, args, state, control, **k):
            if a.profile and state.global_step == P0:
                prof[0] = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=True); prof[0].__enter__()
            s.b = time.perf_counter()
        def on_step_end(s, args, state, control, **k):
            s.t.append(time.perf_counter() - s.b)
            if a.profile and state.global_step == a.steps: wall.extend(s.t[P0:]); prof[0].__exit__(None, None, None)
    gen = []; nflt = []; PH = [["before", 1e9, 0]]
    def _headpack():
        try:
            from unsloth_zoo.cpu import fp16_decode as f; return sum(v[1] is not None for v in f._PACKS.values())
        except Exception: return None
    def _huge():
        try: return [int(l.split()[1]) >> 10 for l in open("/proc/self/smaps_rollup") if l.startswith(("AnonHuge", "Anonymous"))] + [open("/sys/kernel/mm/transparent_hugepage/enabled").read().strip()]
        except Exception: return None
    def faults():
        try:
            import resource; return resource.getrusage(resource.RUSAGE_SELF).ru_minflt
        except ImportError: return psutil.Process().memory_info().num_page_faults
    if a.task == "grpo":
        pass
    extra = {"reward_funcs": [lambda completions, **k: [float(len(set(z)) % 7) for z in completions]]} if a.task in ("grpo", "rloo") else {}
    cb = CB(); tr = Tr(model=model, args=C(**c), train_dataset=ds, processing_class=tok, callbacks=[cb], **extra)
    if a.task in ("grpo", "rloo"):
        orig = tr.model.generate
        def generate(*x, **k):
            def look(): return [round((_r0.available_ram() or 0) / 2 ** 30, 2), sum(v[2] is not None for v in getattr(_d0, "_KEPT", {}).values())]
            PH.append(["rollout", 1e9, 0]); t = time.perf_counter(); f0 = faults(); look0 = look()
            with torch.profiler.record_function("CPUT_GENERATE"): o = orig(*x, **k)
            q = o if torch.is_tensor(o) else o.sequences; ids = k.get("input_ids", x[0] if x else None)
            PH.append(["train", 1e9, 0]); nflt.append(faults() - f0); R.setdefault("rounds", []).append(dict(as_before=getattr(getattr(_r0, "kept_beside_steps", None), "as_before", None), head=_headpack(), mem=R["_ms"]() if callable(R.get("_ms")) else None, huge=_huge(), eng=_d0.ENGAGED[0], unpacked=round(getattr(getattr(_r0, "kept_beside_steps", None), "unpacked", 0) / 2 ** 30, 2), free_before=look0[0], kept_before=look0[1], free_after=look()[0], kept_after=look()[1])); gen.append((time.perf_counter() - t, q.shape[0], q.shape[1] - (ids.shape[1] if ids is not None else 0))); return o
        tr.model.generate = generate
    if a.hook: exec(open(os.path.join(HERE, a.hook + ".py")).read(), {"R": R, "model": model, "trainer": tr, "a": a, "tok": tok, "rss": rss_gb})
    import threading, psutil
    low = [psutil.virtual_memory().available, psutil.swap_memory().used, 0, False]; R["avail_before_train_gb"] = round(low[0] / 1024 ** 3, 2); swap0 = low[1]
    KEPT_PEAK = [0]
    def watch():
        while not low[3]:
            a1 = _r0.available_ram(); PH[-1][1] = min(PH[-1][1], round((a1 or 0) / 2 ** 30, 2)); PH[-1][2] = max(PH[-1][2], round((psutil.swap_memory().used - swap0) / 2 ** 30, 2))
            KEPT_PEAK[0] = max(KEPT_PEAK[0], round(getattr(_d0, "_TRAINING_BYTES", [0])[0] / 2 ** 30, 2))
            low[0] = min(low[0], psutil.virtual_memory().available); low[2] = max(low[2], psutil.swap_memory().used - swap0); time.sleep(0.1)
    threading.Thread(target=watch, daemon=True).start()
    def memstat():
        try:
            b = "/sys/fs/cgroup" + open("/proc/self/cgroup").read().strip().split("::")[-1]
            m = dict(l.split() for l in open(b + "/memory.stat")); m["current"] = open(b + "/memory.current").read()
            return {k: round(int(m[k]) / 2 ** 30, 2) for k in ("current", "anon", "inactive_file", "active_file", "file_mapped", "file", "slab", "shmem")}
        except Exception as e: return repr(e)[:80]
    R["memstat"] = memstat(); R["_ms"] = memstat
    u0 = os.times(); w0 = time.perf_counter()
    tr.train()
    low[3] = True; R["min_avail_gb"] = round(low[0] / 1024 ** 3, 2); R["swap_grown_gb"] = round(low[2] / 1024 ** 3, 2)
    u1 = os.times(); w1 = time.perf_counter()
    R.update(train_s=w1 - w0, cpu_util=round((u1.user - u0.user + u1.system - u0.system) / (w1 - w0), 2), sys_share=round((u1.system - u0.system) / max(1e-9, u1.user - u0.user + u1.system - u0.system), 3))
    s = cb.t[1:P0] if a.profile else cb.t[1:]
    R.pop("_ms", None)
    R["steps"] = [round(x, 4) for x in cb.t]; R["step_med"] = round(statistics.median(s or cb.t), 4)
    H = tr.state.log_history
    R["losses"] = [h["loss"] for h in H if "loss" in h]; R["grad_norms"] = [h.get("grad_norm") for h in H if "loss" in h]
    R["num_tokens"] = [h.get("num_tokens") for h in H if "loss" in h][-1:]
    R["gen_faults"] = nflt; R["phases"] = PH
    try:
        from unsloth_zoo.cpu import dense_decode as _dd
        from unsloth_zoo.cpu import kept_weights as _kw, runtime as _rt
        R["engaged"] = [_dd.ENGAGED[0], _kw.ENGAGED[0]]; R["cgroup_room"] = getattr(_rt, "_cgroup_memory_headroom", lambda: None)()
        R["pack_gb"] = round(sum(2 * m.in_features * m.out_features for m, v in _dd._KEPT.items() if v[2] is not None) / 2 ** 30, 2); R["train_kept_gb"] = KEPT_PEAK[0]
        R["packs"] = [sum(v[2] is not None for v in _dd._KEPT.values()), sum(v[2] is None for v in _dd._KEPT.values())]; R["pack_times"] = getattr(_dd, "_BUILD_S", None)
    except Exception: pass
    if gen: R["generate"] = [(round(g[0], 3), g[1], g[2], round(g[1] * g[2] / g[0], 1)) for g in gen]
    R["peak_rss_gb"] = round(rss_gb(), 3); R["threads"] = torch.get_num_threads()
    R["optimizer"] = type(getattr(tr.optimizer, "optimizer", tr.optimizer)).__name__
    R["autocast"] = [bool(tr.args.bf16), bool(tr.args.fp16), bool(tr.args.gradient_checkpointing)]
    R["sha"] = hashlib.sha256(b"".join(q.detach().float().numpy().tobytes() for n, q in sorted(model.named_parameters()) if q.requires_grad)).hexdigest()[:16]
    if prof[0] is not None: R.update(summarise(prof[0], wall, vocab, a.rank))
    json.dump(R, open(a.out, "w"), default=str)
    sys.stdout.flush(); sys.stderr.flush(); os._exit(0)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if "--child" in sys.argv: sys.exit(child(sys.argv[1:]))
    import argparse
    p = argparse.ArgumentParser(); p.add_argument("--arms", required=True); p.add_argument("--out", required=True); p.add_argument("--deps", default="psutil gguf bitsandbytes")
    p.add_argument("--budget-min", type=float, default=45); p.add_argument("--tiny", action="store_true")
    a = p.parse_args(); a.out = os.path.abspath(a.out); sys.exit(parent(a))
