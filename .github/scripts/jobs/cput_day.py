"""One user session on a CPU, phase by phase: seconds, peak RAM of the process, lowest free RAM, page file. One process per model."""
import argparse, json, os, platform, subprocess, sys, time
p = argparse.ArgumentParser(); p.add_argument("--out", default="o.json"); p.add_argument("--tiny", action="store_true"); p.add_argument("--child"); p.add_argument("--models", default=""); a = p.parse_args()
M = {"q17-gguf": ("unsloth/Qwen3-1.7B-GGUF", "Qwen3-1.7B-Q4_K_M.gguf", 0), "q4b-nf4": ("unsloth/Qwen3-4B-unsloth-bnb-4bit", "", 1), "q4b-gguf": ("unsloth/Qwen3-4B-GGUF", "Qwen3-4B-Q4_K_M.gguf", 0),
     "l1b-16": ("unsloth/Llama-3.2-1B-Instruct", "", 0), "g1b-16": ("unsloth/gemma-3-1b-it", "", 0), "q17-16": ("unsloth/Qwen3-1.7B", "", 0)}
if not a.child:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "psutil", "gguf", "bitsandbytes"], check=False)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import cput_bench
    res = {"info": cput_bench.cpu_info(), "passed": True, "arms": {}}; print(res["info"], flush=True)
    for m in (a.models.split(",") if a.models else M):
        env = {k: v for k, v in os.environ.items() if not k.startswith("UNSLOTH_")}; env.update(PYTHONUTF8="1", TOKENIZERS_PARALLELISM="false")
        if M[m][2]: env["UNSLOTH_CPU_LOAD_IN_4BIT"] = "1"
        out = os.path.abspath(m + ".json"); wd = os.path.abspath("day_" + m); os.makedirs(wd, exist_ok=True)
        try: r = subprocess.run([sys.executable, os.path.abspath(__file__), "--child", m, "--out", out], env=env, cwd=wd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", timeout=1500); tail = r.stdout[-3000:]; notes = [l[:260] for l in r.stdout.splitlines() if "Unsloth" in l][:40]
        except subprocess.TimeoutExpired as e: tail = "TIMEOUT " + str(e.stdout)[-2000:]; notes = []
        d = json.load(open(out)) if os.path.exists(out) else {"phases": []}; d["tail"] = tail if not d.get("done") else ""; d["notes"] = notes
        res["arms"][m] = d; json.dump(res, open(a.out, "w"), indent=1); print("==", m, flush=True)
        for x in d["phases"]: print("  ", x, flush=True)
        if d["tail"]: print(d["tail"][-1500:], flush=True)
        import shutil; shutil.rmtree(wd, ignore_errors=True)
    json.dump(res, open(a.out, "w"), indent=1); sys.exit(0)
import threading, psutil
me = psutil.Process(); GB = 1024 ** 3; S = {"phases": []}; st = [0, 1 << 60, 0]
def watch():
    while True: st[0] = max(st[0], me.memory_info().rss); st[1] = min(st[1], psutil.virtual_memory().available); st[2] = max(st[2], psutil.swap_memory().used); time.sleep(0.05)
threading.Thread(target=watch, daemon=True).start()
def phase(n, f):
    st[0], st[1], st[2] = 0, 1 << 60, 0; sw = psutil.swap_memory().used; t = time.perf_counter(); err = None; r = None
    try: r = f()
    except BaseException as e:
        import traceback; err = repr(e)[:300]; traceback.print_exc()
    time.sleep(0.12); S["phases"].append(dict(phase=n, s=round(time.perf_counter() - t - 0.12, 1), peak=round(st[0] / GB, 2), after=round(me.memory_info().rss / GB, 2), low_free=round(st[1] / GB, 2), swap=round((st[2] - sw) / GB, 2), **({"error": err} if err else {})))
    json.dump(S, open(a.out, "w")); print(S["phases"][-1], flush=True); return r
name, f, bits = M[a.child]
def imp():
    global torch, trl, FL
    import unsloth; from unsloth import FastLanguageModel as FL; import torch, trl
phase("import", imp)
from huggingface_hub import snapshot_download, hf_hub_download
phase("download (not Unsloth)", lambda: hf_hub_download(name, f) if f else snapshot_download(name, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja", "*.model"]))
kw = dict(gguf_file=f, gguf_packed=True) if f else {}
model, tok = phase("load", lambda: FL.from_pretrained(name, max_seq_length=1024, load_in_4bit=bool(bits), **kw)); tok = getattr(tok, "tokenizer", tok)
model = phase("add LoRA", lambda: FL.get_peft_model(model, r=16, lora_alpha=16, use_gradient_checkpointing="unsloth", random_state=0, target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
from datasets import load_dataset
def data():
    ds = load_dataset("yahma/alpaca-cleaned", split="train[:20000]"); return ds.map(lambda r: {"text": [f"### Instruction:\n{i}\n{x}\n### Response:\n{o}" for i, x, o in zip(r["instruction"], r["input"], r["output"])]}, batched=True, remove_columns=ds.column_names)
ds = phase("dataset 20,000 rows (not Unsloth)", data)
C = trl.SFTConfig(output_dir="ck", per_device_train_batch_size=2, max_steps=5, logging_steps=1, report_to="none", save_strategy="steps", save_steps=5, dataset_text_field="text", max_length=1024, per_device_eval_batch_size=2)
tr = phase("make trainer (tokenize)", lambda: trl.SFTTrainer(model=model, args=C, train_dataset=ds, eval_dataset=ds.select(range(16)), processing_class=tok))
phase("train 5 steps, checkpoint", lambda: tr.train())
phase("evaluate 16 rows", lambda: tr.evaluate())
def gen(n):
    FL.for_inference(model); ids = tok("Write a short story about a lighthouse keeper.", return_tensors="pt")
    with torch.no_grad(): return model.generate(**ids, max_new_tokens=n, min_new_tokens=n, do_sample=False)
phase("first answer, 64 tokens", lambda: gen(64)); phase("second answer, 64 tokens", lambda: gen(64))
phase("train again, 3 steps", lambda: (FL.for_training(model), setattr(tr.args, "max_steps", 3), tr.train()))
phase("save adapter", lambda: model.save_pretrained("adapter"))
if not bits:
    phase("save merged", lambda: model.save_pretrained_merged("merged", tok)) if not f else None
    phase("GGUF q4_k_m", lambda: model.save_pretrained_gguf("g", tok, quantization_method="q4_k_m"))
def reload():
    global model, tr
    import gc; tr = None; model = None; gc.collect(); return FL.from_pretrained("adapter", max_seq_length=1024, load_in_4bit=bool(bits), **kw)
model = phase("load the adapter again", reload)
S["done"] = True; json.dump(S, open(a.out, "w")); sys.stdout.flush(); os._exit(0)
