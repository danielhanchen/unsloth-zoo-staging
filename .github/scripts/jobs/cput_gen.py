"""Rollout time (4 x 48 tokens, train mode) with the adapter, without it, and of a tiny copy of the model (per-op overhead only).
python jobs/cput_gen.py --out x.json [--tiny]"""
import argparse, json, os, statistics, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))


def child(a):
    import unsloth, torch
    from unsloth import FastLanguageModel
    kw = {"gguf_file": a.gguf, "gguf_packed": True} if a.gguf else {}
    model, tok = FastLanguageModel.from_pretrained(a.model, max_seq_length = 512, load_in_4bit = a.bits == 4, **kw)
    tok = getattr(tok, "tokenizer", tok)
    if a.small:
        from transformers import AutoConfig, AutoModelForCausalLM
        cfg = model.config.__class__(**{**model.config.to_dict(), "hidden_size": 64, "intermediate_size": 128, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16, "vocab_size": 1000, "pad_token_id": 0, "bos_token_id": 1, "eos_token_id": 2})
        small = AutoModelForCausalLM.from_config(cfg, dtype = model.dtype if model.dtype.is_floating_point else torch.float32)
        for k, v in vars(model).items():
            if k.startswith("_unsloth_cpu"): setattr(small, k, v)
        small.max_seq_length = 512; model = small
    model = FastLanguageModel.get_peft_model(model, r = 16, lora_alpha = 16, random_state = 3407, target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model.train(); assert unsloth._IS_CPU_BACKEND, "not the CPU route"
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(5, 900, (4, 20), generator = g); mask = torch.ones_like(ids)
    def once(off):
        torch.manual_seed(1); t = time.perf_counter()
        with torch.no_grad():
            f = lambda: model.generate(input_ids = ids, attention_mask = mask, max_new_tokens = 48, min_new_tokens = 48, do_sample = True, pad_token_id = 0)
            if off:
                with model.disable_adapter(): f()
            else: f()
        return time.perf_counter() - t
    once(False); once(True)
    r = {"lora": [], "nolora": []}
    for i in range(5):
        for off in ((False, True) if i % 2 else (True, False)): r["nolora" if off else "lora"].append(round(once(off), 3))
    r = {**r, "med": {k: statistics.median(v) for k, v in r.items()}, "threads": torch.get_num_threads(), "cap": torch.backends.cpu.get_cpu_capability()}
    json.dump(r, open(a.out, "w")); print(r, flush = True); os._exit(0)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for n in ("--model", "--gguf", "--out", "--deps"): p.add_argument(n, default = "")
    p.add_argument("--bits", type = int, default = 16); p.add_argument("--small", action = "store_true"); p.add_argument("--child", action = "store_true"); p.add_argument("--tiny", action = "store_true")
    a = p.parse_args(); a.out = os.path.abspath(a.out)
    if a.child: child(a)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "psutil", "gguf", "bitsandbytes"])
    try:
        cpu = subprocess.check_output(["powershell", "-c", "(Get-CimInstance Win32_Processor).Name"], text = True).strip() if os.name == "nt" else \
            [l for l in subprocess.check_output(["lscpu"], text = True).splitlines() if "Model name" in l][0].split(":")[1].strip()
    except Exception as e: cpu = str(e)
    out = {"cpu": cpu, "arms": {}}
    A = {"q16": ["--model", "unsloth/Qwen3-0.6B"], "q16small": ["--model", "unsloth/Qwen3-0.6B", "--small"], "l16": ["--model", "unsloth/Llama-3.2-1B-Instruct"],
         "qnf": ["--model", "unsloth/Qwen3-0.6B-bnb-4bit", "--bits", "4"], "qq4": ["--model", "unsloth/Qwen3-0.6B-GGUF", "--gguf", "Qwen3-0.6B-Q4_K_M.gguf"]}
    if os.environ.get("CPUT_DRY"): A = {k: A[k] for k in os.environ["CPUT_DRY"].split(",")}
    for k in [k for k in os.environ if k.startswith("UNSLOTH_")]: del os.environ[k]
    for n, x in A.items():
        o = a.out + n; r = subprocess.run([sys.executable, os.path.abspath(__file__), "--child", "--out", o, *x], capture_output = True, text = True, errors = "replace")
        out["arms"][n] = json.load(open(o)) if os.path.exists(o) else {"failed": (r.stdout + r.stderr)[-1500:]}
        print(n, out["arms"][n], flush = True); json.dump(out, open(a.out, "w"))
    out["passed"] = all("med" in v for v in out["arms"].values()); json.dump(out, open(a.out, "w")); sys.exit(0 if out["passed"] else 1)
