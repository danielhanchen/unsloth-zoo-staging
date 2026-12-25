"""A normal user trains on the processor with optim = "adamw_8bit" and bitsandbytes installed: CPU build and CUDA build of torch (no card), release and main."""
import argparse, json, os, platform, subprocess, sys, urllib.request, shutil
p = argparse.ArgumentParser(); p.add_argument("--out"); p.add_argument("--tiny", action = "store_true"); p.add_argument("--child"); a = p.parse_args()
if a.child:
    import torch, unsloth, unsloth_zoo
    from unsloth import FastLanguageModel
    import bitsandbytes
    from datasets import Dataset
    from trl import SFTTrainer, SFTConfig
    print("STACK torch", torch.__version__, "available", torch.cuda.is_available(), "count", torch.cuda.device_count(), "backend", unsloth_zoo.device_type.DEVICE_TYPE if hasattr(unsloth_zoo, "device_type") else "?",
          "unsloth", unsloth.__version__, unsloth.__file__, "bnb", bitsandbytes.__version__, "CVD", repr(os.environ.get("CUDA_VISIBLE_DEVICES")), flush = True)
    model, tok = FastLanguageModel.from_pretrained("unsloth/Qwen3-0.6B-bnb-4bit", max_seq_length = 128, load_in_4bit = True)
    model = FastLanguageModel.get_peft_model(model, r = 8, lora_alpha = 8, target_modules = ["q_proj", "v_proj"], use_gradient_checkpointing = "unsloth")
    more = {} if a.child == "default" else {"optim": a.child}
    tr = SFTTrainer(model = model, processing_class = tok, train_dataset = Dataset.from_dict({"text": ["one two three four five six seven"] * 8}),
                    args = SFTConfig(output_dir = "ck", max_steps = 3, per_device_train_batch_size = 1, logging_steps = 1, report_to = "none", save_strategy = "no", dataset_text_field = "text", **more))
    tr.train(); opt = tr.optimizer; opt = getattr(opt, "optimizer", opt)
    print("DONE", type(opt).__module__, type(opt).__name__, "optim", str(tr.args.optim), "losses", [h["loss"] for h in tr.state.log_history if "loss" in h], flush = True); os._exit(0)
a.out = os.path.abspath(a.out); sys.stdout.reconfigure(encoding = "utf-8", errors = "replace")
R = {"job": "cput_opt", "passed": True, "system": platform.platform(), "rows": []}
run = lambda *c, **k: subprocess.run(list(c), check = True, **k)
root = os.path.abspath("opt_work"); os.makedirs(root, exist_ok = True); main = os.path.join(root, "main")
for repo in ("unsloth", "unsloth-zoo"):
    sha = json.load(urllib.request.urlopen(f"https://api.github.com/repos/unslothai/{repo}/commits/main"))["sha"]; R[repo] = sha
    run(sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--target", main, f"https://github.com/unslothai/{repo}/archive/{sha}.zip")
clean = {k: v for k, v in os.environ.items() if not k.startswith(("UNSLOTH_", "PYTHONPATH", "CUDA_VISIBLE"))}; clean.update(PYTHONUTF8 = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1")
for build in ("cpu", "cu130"):
    v = os.path.join(root, "v_" + build); run(sys.executable, "-m", "venv", v); py = os.path.join(v, "Scripts/python.exe" if os.name == "nt" else "bin/python")
    run(py, "-m", "pip", "install", "-q", "torch==2.14.1", "torchvision", "--index-url", "https://download.pytorch.org/whl/" + build, "--extra-index-url", "https://pypi.org/simple")
    run(py, "-m", "pip", "install", "-q", "unsloth==2026.12.16", "unsloth_zoo", "bitsandbytes", "gguf", "psutil")
    R["freeze_" + build] = [l for l in run(py, "-m", "pip", "freeze", stdout = subprocess.PIPE, text = True).stdout.split("\n") if any(k in l.lower() for k in ("torch", "bitsand", "unsloth", "trl", "transformers"))]; print(R["freeze_" + build], flush = True)
    for tree in ("release", "main"):
        for optim, env in (("default", {}), ("adamw_8bit", {}), ("adamw_8bit", {"CUDA_VISIBLE_DEVICES": ""}), ("adamw_8bit", {"CUDA_VISIBLE_DEVICES": "-1"}), ("adamw_8bit", {"UNSLOTH_CPU_8BIT_OPTIMIZER": "1"})):
            e = {**clean, **env}
            if tree == "main": e["PYTHONPATH"] = main
            q = subprocess.run([py, os.path.abspath(__file__), "--child", optim], env = e, cwd = root, stdout = subprocess.PIPE, stderr = subprocess.STDOUT, text = True, encoding = "utf-8", errors = "replace")
            L = q.stdout.split("\n"); row = dict(torch = build, tree = tree, optim = optim, env = env, rc = q.returncode, stack = [l for l in L if l.startswith("STACK")], done = [l for l in L if "DONE " in l], said = [l[:200] for l in L if "optim =" in l], tail = "" if "DONE " in q.stdout else q.stdout[-1500:])
            R["rows"].append(row); R["passed"] &= bool(row["done"]); print("ROW", json.dumps(row), flush = True); json.dump(R, open(a.out, "w"), indent = 1)
    shutil.rmtree(v, ignore_errors = True)
