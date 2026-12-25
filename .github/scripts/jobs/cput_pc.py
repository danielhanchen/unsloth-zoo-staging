"""Finetuning on the processor of this PC: Unsloth as of this morning against today's. No GPU, no compiler, published wheels only.

    python cpu_pc.py                 (native Windows or Linux, Python 3.11 to 3.13, about 3 GB of downloads)

Makes a folder cpu_pc_work beside itself, runs short trainings one after another (before, after, after, before) and prints
one table: seconds per step, seconds from the start of Python to the end of the first step, peak RAM."""
import argparse, json, os, platform, shutil, statistics, subprocess, sys, time

BEFORE = {"unsloth": "4cdf568880ea18745e6eb2d618609639d506d4cc", "unsloth-zoo": "152a4189ea9453c5d349422d7bc0f84bb1fbdc3a"}
AFTER = {"unsloth": "main", "unsloth-zoo": "main"}
DEPS = ["torch==2.16.0", "transformers==5.27.1", "trl==1.20.0", "bitsandbytes", "gguf", "psutil", "hf_xet", "unsloth", "unsloth_zoo"]
NF4, GGUF, FILE = "unsloth/Qwen3-0.6B-bnb-4bit", "unsloth/Qwen3-0.6B-GGUF", "Qwen3-0.6B-Q4_K_M.gguf"
TASKS = {"SFT nf4": ("sft", NF4, 7), "SFT Q4_K_M": ("sft", GGUF, 7), "GRPO Q4_K_M": ("grpo", GGUF, 5)}


def child(a):
    import inspect, random, threading
    import unsloth, unsloth_zoo
    from unsloth import FastLanguageModel
    import bitsandbytes, psutil, torch, trl
    from datasets import Dataset
    from transformers import TrainerCallback
    assert unsloth.__file__.startswith(a.tree) and unsloth_zoo.__file__.startswith(a.tree), (unsloth.__file__, unsloth_zoo.__file__)
    task, name, steps = TASKS[a.child]
    steps = 2 if task == "grpo" and os.path.basename(a.tree) == "before" else steps  # every step of the old code takes as long
    low, stop, page = [1 << 60], [], psutil.swap_memory().used
    def watch():
        while not stop: low[0] = min(low[0], psutil.virtual_memory().available); time.sleep(0.1)
    threading.Thread(target = watch, daemon = True).start()
    extra = {"gguf_file": FILE, "gguf_packed": True} if name == GGUF else {}
    model, tok = FastLanguageModel.from_pretrained(name, max_seq_length = 512, load_in_4bit = name == NF4, **extra)
    tok = getattr(tok, "tokenizer", tok)
    model = FastLanguageModel.get_peft_model(model, r = 16, lora_alpha = 16, random_state = 3407, use_gradient_checkpointing = "unsloth",
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    words = ("the river carries small stones past the old mill while farmers count seeds and ask how much rain the next week will "
             "bring because every field needs water light and time to grow").split()
    rng = random.Random(0); text = lambda n: " ".join(rng.choice(words) for _ in range(n))
    c = dict(output_dir = "ck", max_steps = steps, learning_rate = 2e-4, logging_steps = 1, seed = 3407, report_to = "none", save_strategy = "no")
    if task == "sft":
        names = inspect.signature(trl.SFTConfig.__init__).parameters
        c["max_length" if "max_length" in names else "max_seq_length"] = 512
        cfg = trl.SFTConfig(per_device_train_batch_size = 2, dataset_text_field = "text", **c); cls, more = trl.SFTTrainer, {}
        ds = Dataset.from_dict({"text": [text(700) for _ in range(40)]})
    else:
        cfg = trl.GRPOConfig(per_device_train_batch_size = 4, num_generations = 4, max_completion_length = 48, generation_kwargs = {"min_new_tokens": 48}, **c)
        cls, more = trl.GRPOTrainer, {"reward_funcs": [lambda completions, **k: [float(len(set(z)) % 7) for z in completions]]}
        ds = Dataset.from_dict({"prompt": ["Write about this: " + text(20) for _ in range(40)]})
    class Clock(TrainerCallback):
        t, first = [], None
        def on_step_begin(s, *x, **k): s.b = time.perf_counter()
        def on_step_end(s, *x, **k):
            s.t.append(round(time.perf_counter() - s.b, 3))
            if s.first is None: s.first = time.time() - a.started
    clock = Clock(); tr = cls(model = model, args = cfg, train_dataset = ds, processing_class = tok, callbacks = [clock], **more)
    tr.train(); stop.append(1)
    m = psutil.Process().memory_info()
    peak = getattr(m, "peak_wset", None)
    if peak is None:
        import resource; peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    json.dump({"steps": clock.t, "first_step_after_s": round(clock.first, 1), "peak_ram_gb": round(peak / 2 ** 30, 2), "lowest_free_ram_gb": round(low[0] / 2 ** 30, 2),
               "page_file_growth_gb": round((psutil.swap_memory().used - page) / 2 ** 30, 2), "threads": torch.get_num_threads(), "bf16": bool(tr.args.bf16),
               "losses": [h["loss"] for h in tr.state.log_history if "loss" in h], "bitsandbytes": bitsandbytes.__file__}, open(a.out, "w"))
    sys.stdout.flush(); os._exit(0)


def cpu_info():
    out = {"system": platform.platform(), "logical": os.cpu_count()}
    try:
        if os.name == "nt":
            q = "Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors | ConvertTo-Json"
            out["cpu"] = json.loads(subprocess.check_output(["powershell", "-NoProfile", "-Command", q], text = True))
        else: out["cpu"] = next(l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except Exception as e: out["cpu"] = repr(e)
    return out


def main():
    p = argparse.ArgumentParser(); p.add_argument("--minutes", type = float, default = 38); p.add_argument("--out", default = "cpu_pc_result.json")
    p.add_argument("--after-core", default = AFTER["unsloth"]); p.add_argument("--after-zoo", default = AFTER["unsloth-zoo"]); p.add_argument("--tiny", action = "store_true")
    p.add_argument("--child"); p.add_argument("--tree"); p.add_argument("--started", type = float)
    a = p.parse_args()
    if a.child: return child(a)
    t0 = time.time(); left = lambda: a.minutes * 60 - (time.time() - t0); a.out = os.path.abspath(a.out)
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cpu_pc_work"); shutil.rmtree(root, ignore_errors = True); os.makedirs(root)
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("UNSLOTH_", "PYTHONPATH", "OMP_", "MKL_", "KMP_"))}
    clean.update(PYTHONUTF8 = "1", CUDA_VISIBLE_DEVICES = "", TOKENIZERS_PARALLELISM = "false", HF_HUB_DISABLE_PROGRESS_BARS = "1")
    run = lambda *c, **k: subprocess.run(list(c), env = clean, cwd = root, check = True, **k)
    print("making the environment", flush = True)
    run(sys.executable, "-m", "venv", "v"); py = os.path.join(root, "v", *(["Scripts", "python.exe"] if os.name == "nt" else ["bin", "python"]))
    index = [] if os.name == "nt" else ["--extra-index-url", "https://download.pytorch.org/whl/cpu"]
    run(py, "-m", "pip", "install", "-q", "--disable-pip-version-check", *DEPS, *index)
    res = {"job": "cpu_pc", "passed": True, "info": cpu_info(), "versions": {}, "runs": []}
    for tree, pins in (("before", BEFORE), ("after", {"unsloth": a.after_core, "unsloth-zoo": a.after_zoo})):
        for repo, ref in pins.items():
            if len(ref) != 40:
                import urllib.request
                ref = json.load(urllib.request.urlopen(f"https://api.github.com/repos/unslothai/{repo}/commits/{ref}"))["sha"]
            res["versions"][f"{tree} {repo}"] = ref
            run(py, "-m", "pip", "install", "-q", "--disable-pip-version-check", "--no-deps", "--target", os.path.join(root, tree), f"https://github.com/unslothai/{repo}/archive/{ref}.zip")
    print("downloading the two models", flush = True)
    run(py, "-c", f"from huggingface_hub import snapshot_download as d, hf_hub_download as f; d({NF4!r}); f({GGUF!r}, {FILE!r}); d({GGUF!r}, allow_patterns=['*.json','*.jinja','*.txt'])")
    res["packages"] = run(py, "-m", "pip", "freeze", capture_output = True, text = True).stdout.split("\n")
    res["setup_s"] = round(time.time() - t0); print(f"ready after {res['setup_s']} s", res["info"], flush = True)
    order = [(t, tree) for trees in (("before", "after"), ("after", "before"), ("before", "after")) for t in TASKS
             for tree in (trees if t != "GRPO Q4_K_M" else ("after", "before"))]  # the old GRPO is the slowest run by far: last
    longest = {}
    for n, (task, tree) in enumerate(order):
        if left() < 1.2 * longest.get(task, 60) + 10: print("time is up, not started:", task, tree, flush = True); continue
        out = os.path.join(root, f"{n}.json"); env = dict(clean, PYTHONPATH = os.path.join(root, tree)); t = time.time()
        try:
            r = subprocess.run([py, os.path.abspath(__file__), "--child", task, "--tree", os.path.join(root, tree), "--started", str(t), "--out", out], env = env, cwd = root,
                               stdout = subprocess.PIPE, stderr = subprocess.STDOUT, text = True, encoding = "utf-8", errors = "replace", timeout = max(60, left()))
            text = r.stdout
        except subprocess.TimeoutExpired as e: text = "stopped, no time left"
        d = json.load(open(out)) if os.path.exists(out) else {"failed": text[-4000:]}
        longest[task] = max(longest.get(task, 0), time.time() - t); d.update(task = task, tree = tree, whole_s = round(time.time() - t, 1)); res["runs"].append(d)
        res["passed"] &= "failed" not in d; json.dump(res, open(a.out, "w"), indent = 1); print(task, tree, {k: v for k, v in d.items() if k not in ("task", "tree", "losses")}, flush = True)
    lines = ["| Run | | Before | After |", "|---|---|---|---|"]
    med = lambda task, tree, f: (lambda v: statistics.median(v) if v else float("nan"))([f(d) for d in res["runs"] if d["task"] == task and d["tree"] == tree and "steps" in d])
    for task in TASKS:
        for label, f in (("seconds per step", lambda d: statistics.median(d["steps"][3:] or d["steps"][1:])), ("start to end of first step, s", lambda d: d["first_step_after_s"]),
                         ("peak RAM, GB", lambda d: d["peak_ram_gb"]), ("lowest free RAM, GB", lambda d: d["lowest_free_ram_gb"])):
            lines.append(f"| {task} | {label} | {med(task, 'before', f):.2f} | {med(task, 'after', f):.2f} |")
    res["table"] = lines; res["minutes"] = round((time.time() - t0) / 60, 1); json.dump(res, open(a.out, "w"), indent = 1)
    print("\n".join(lines)); print("minutes", res["minutes"], "result", a.out)


if __name__ == "__main__":
    main()
