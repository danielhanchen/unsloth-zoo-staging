"""G252 micro: CPU train-mode rollout decode with unmerged LoRA adapters (what GRPO decodes through today) against the
same model with the adapters disabled (lower bound: no LoRA dispatch) and merged into the base weights (peft
merge_adapter; timing only, merge / unmerge outside the timed region). Qwen3-0.6B, r 16, 7 targets, greedy,
2 rows x 64 prompt tokens, N new tokens. Interleaved repeats; median s per generate and per token.

    python jobs/cpu_lora_decode_micro.py --out cpu_lora_decode_micro.json   # --tiny accepted (CI)
"""
import argparse, json, os, platform, statistics, sys, time
os.environ.setdefault("UNSLOTH_FORCE_GPU_PATH", "1") if sys.platform == "darwin" else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default = "cpu_lora_decode_micro.json")
    p.add_argument("--tiny", action = "store_true")
    p.add_argument("--new", default = "64,256")
    p.add_argument("--reps", type = int, default = 3)
    a = p.parse_args()
    # CI job env forces the GPU init path (cpu_matrix.py clears the same keys); a CPU user never sets these.
    for k in ("UNSLOTH_ZOO_DISABLE_GPU_INIT", "UNSLOTH_ALLOW_CPU", "UNSLOTH_IS_PRESENT", "UNSLOTH_COMPILE_DISABLE"):
        os.environ.pop(k, None)
    import torch
    from unsloth import FastLanguageModel
    model, tok = FastLanguageModel.from_pretrained("unsloth/Qwen3-0.6B", max_seq_length = 1024, load_in_4bit = False)
    model = FastLanguageModel.get_peft_model(model, r = 16, lora_alpha = 16,
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    for n, prm in model.named_parameters():
        if "lora_B" in n:
            torch.nn.init.normal_(prm, std = 0.02)
    model.train()
    words = "the quick brown fox jumps over the lazy dog while a small cat sleeps in the warm sun".split()
    prompt = " ".join(words[j % len(words)] for j in range(64))
    enc = tok([prompt, prompt], return_tensors = "pt")
    base_dtype = str(next(prm for n, prm in model.named_parameters() if "q_proj.base_layer" in n).dtype)
    rows = []
    for new in [int(x) for x in a.new.split(",")]:
        def gen():
            t = time.perf_counter()
            with torch.no_grad():
                model.generate(**enc, max_new_tokens = new, min_new_tokens = new, do_sample = False)
            return time.perf_counter() - t
        res = {}
        gen()  # warm-up
        for rep in range(a.reps):
            for arm in ("lora", "noadapter", "merged"):
                if arm == "noadapter":
                    with model.disable_adapter():
                        dt = gen()
                elif arm == "merged":
                    model.merge_adapter(); dt = gen(); model.unmerge_adapter()
                else:
                    dt = gen()
                res.setdefault(arm, []).append(round(dt, 4))
                print(new, rep, arm, round(dt, 3), flush = True)
        med = {k: statistics.median(v) for k, v in res.items()}
        rows.append({"new_tokens": new, "s": res, "median_s": med, "ms_per_token": {k: round(1e3 * v / new, 2) for k, v in med.items()},
                     "vs_lora_pct": {k: round(100 * (v / med["lora"] - 1), 1) for k, v in med.items()}})
        print(rows[-1], flush = True)
    env = {"platform": platform.platform(), "machine": platform.machine(), "processor": platform.processor(),
           "torch": torch.__version__, "threads": torch.get_num_threads(), "base_dtype": base_dtype}
    json.dump({"env": env, "rows": rows}, open(a.out, "w"), indent = 1)


if __name__ == "__main__":
    sys.exit(main())
