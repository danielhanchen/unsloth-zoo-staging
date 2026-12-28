"""DeepSeek V4 on MLX: main against the patch, one process per arm. --mode train | decode."""
import argparse, json, os, statistics, subprocess, sys, tempfile, time
from pathlib import Path


def config(big, topk=64):
    c = dict(model_type="deepseek_v4", architectures=["DeepseekV4ForCausalLM"], vocab_size=128, hidden_size=128, moe_intermediate_size=128,
             num_hidden_layers=3, num_attention_heads=4, n_routed_experts=4, num_experts_per_tok=2, q_lora_rank=64, qk_rope_head_dim=16, head_dim=64,
             compress_ratios=[0, 4, 128], sliding_window=16, o_groups=2, o_lora_rank=32, index_n_heads=8, index_head_dim=32, index_topk=topk,
             hc_mult=2, num_hash_layers=0, num_nextn_predict_layers=0, max_position_embeddings=4096, eos_token_id=1, bos_token_id=0, pad_token_id=2,
             torch_dtype="bfloat16", routed_scaling_factor=1.0)
    if big:
        c.update(hidden_size=1024, head_dim=512, num_attention_heads=16, qk_rope_head_dim=64, q_lora_rank=512, o_groups=8, o_lora_rank=512,
                 index_n_heads=64, index_head_dim=128, index_topk=512, sliding_window=128, moe_intermediate_size=512, num_hidden_layers=5, compress_ratios=[0, 4, 128, 4, 128])
    return c


def save_model(folder, cfg, seed=0):
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_vlm.models.deepseek_v4 import language
    from mlx_vlm.models.deepseek_v4.config import ModelConfig
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders
    from transformers import PreTrainedTokenizerFast
    mx.random.seed(seed)
    m = language.LanguageModel(ModelConfig.from_dict(dict(cfg)))
    std = 0.02 if cfg["hidden_size"] > 500 else 0.08
    w = {}
    for k, v in tree_flatten(m.parameters()):
        if mx.issubdtype(v.dtype, mx.floating):
            v = std * mx.random.normal(v.shape) if v.ndim > 1 and "norm" not in k and not k.endswith("ape") else v
            v = v.astype(mx.float32 if "hc" in k or k.endswith(("ape", "attn_sink", "bias")) else getattr(mx, os.environ.get("DT", "bfloat16")))
        w[k] = v
    folder.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(folder / "model.safetensors"), w, metadata={"format": "mlx"})
    (folder / "config.json").write_text(json.dumps(cfg))
    vocab = {t: i for i, t in enumerate(["<s>", "</s>", "<pad>", "<unk>"] + [chr(c) for c in range(32, 127)] + ["\n"])}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Split("", "isolated")
    tok.decoder = decoders.Fuse()
    PreTrainedTokenizerFast(tokenizer_object=tok, bos_token="<s>", eos_token="</s>", pad_token="<pad>", unk_token="<unk>").save_pretrained(folder)


def load(folder, arm, **kw):
    from mlx_vlm.models.deepseek_v4 import language
    if arm == "base":
        language._unsloth_causal_pools = True
        language._unsloth_pool_overlap = True
    from unsloth_zoo.mlx.loader import FastMLXModel
    return (FastMLXModel, *FastMLXModel.from_pretrained(str(folder), load_in_4bit=False, max_seq_length=2048, dtype=os.environ.get("DT", "bfloat16"), **kw))


def lm(model):
    return getattr(model, "language_model", model)


def ids_of(tok, text):
    t = getattr(tok, "tokenizer", tok)
    return t.encode(text, add_special_tokens=False)


def train(arm, folder, out, big):
    import random
    import mlx.core as mx
    FastMLXModel, model, tok = load(folder, arm, full_finetuning=not big)
    from unsloth_zoo.mlx.trainer import MLXTrainer, MLXTrainingConfig
    rnd = random.Random(0)
    word = lambda n: "".join(rnd.choice("abcdefghijklmnop") for _ in range(n))
    if big:
        rows = [{"text": word(1023)} for _ in range(64)]
        model = FastMLXModel.get_peft_model(model, r=16, target_modules=["wq_a", "wkv", "wo_b"], random_state=1)
    else:
        # the answer digit cannot be known from what comes before it
        rows = [{"text": word(26) + "=" + rnd.choice("0123456789") + "."} for _ in range(4096)]
    marks, losses = [], []
    steps = 30 if big else int(os.environ.get("STEPS", 400))
    args = MLXTrainingConfig(output_dir=tempfile.mkdtemp(), report_to="none", max_steps=steps, per_device_train_batch_size=1 if big else 32,
                             gradient_accumulation_steps=1, learning_rate=2e-3, warmup_steps=5, logging_steps=1, max_seq_length=1024,
                             gradient_checkpointing=True)
    trainer = MLXTrainer(model, tok, rows, args=args)
    t = time.time()
    res = trainer.train()
    wall = time.time() - t
    hist = getattr(trainer, "log_history", None) or getattr(getattr(trainer, "state", None), "log_history", [])
    out["log"] = hist[:3] + hist[-3:]
    out["train_s"] = wall
    out["result"] = {k: v for k, v in vars(res).items() if isinstance(v, (int, float))} if hasattr(res, "__dict__") else str(res)
    out["peak_gb"] = mx.get_peak_memory() / 1e9
    if not big:
        model.eval()
        test, nll, hit = [(word(26) + "=", rnd.choice("0123456789")) for _ in range(int(os.environ.get("TESTS", 256)))], 0.0, 0
        for prompt, digit in test:
            row = mx.array([ids_of(tok, prompt + digit)])
            full = lm(model)(row).logits[0, -2].astype(mx.float32)
            nll += (mx.logsumexp(full) - full[row[0, -1]]).item()
            seen = lm(model)(row[:, :-1], cache=lm(model).make_cache()).logits[0, -1]
            hit += int(mx.argmax(seen).item() == row[0, -1].item())
        out["scored_answer_nll_uncached"], out["generated_right"] = nll / len(test), hit / len(test)
    return out


def step_time(arm, folder, out):
    """value_and_grad of a checkpointed LoRA step through the trainer's own patches, timed step by step."""
    import mlx.core as mx, mlx.nn as nn
    FastMLXModel, model, tok = load(folder, arm)
    from unsloth_zoo.mlx import utils
    model = FastMLXModel.get_peft_model(model, r=16, target_modules=["wq_a", "wkv", "wo_b"], random_state=1)
    model.train()
    m = lm(model)
    for T in (511, 1024):
        ids = mx.random.randint(4, 100, (1, T + 1), key=mx.random.key(0))

        def loss(params):
            model.update(params)
            return nn.losses.cross_entropy(m(ids[:, :-1]).logits.astype(mx.float32), ids[:, 1:]).mean()

        utils.acquire_mlx_training_patches(); utils.apply_gradient_checkpointing(model)
        try:
            p = model.trainable_parameters(); f = mx.compile(mx.value_and_grad(loss)); ts = []
            mx.reset_peak_memory()
            for i in range(25):
                t = time.perf_counter(); o = f(p); mx.eval(o); ts.append(time.perf_counter() - t)
            model.update(p)
        finally:
            utils.remove_gradient_checkpointing(model); utils.release_mlx_training_patches()
        out[f"step_ms_{T}"] = [round(1e3 * x, 1) for x in (statistics.median(ts[5:]), min(ts[5:]), max(ts[5:]))]
        out[f"peak_mb_{T}"], out[f"loss_{T}"] = mx.get_peak_memory() / 1e6, o[0].item()
    return out


def decode(arm, folder, out):
    import mlx.core as mx
    _, model, tok = load(folder, arm)
    m = lm(model); m.eval()
    out["parts"] = [len(getattr(c, "caches", ())) for c in m.make_cache()]
    key = mx.random.key(1)
    ids = mx.random.randint(4, 100, (1, 2048 + 400), key=key)
    for label, rows in (("one row", 1), ("four rows", 4)):
        x = mx.repeat(ids, rows, 0)
        if rows == 1:
            c = m.make_cache()
        else:
            from mlx_vlm.generate.ar import _make_cache
            c = _make_cache(m, [0] * rows)
        mx.reset_peak_memory(); t = time.perf_counter()
        for i in range(0, 2048, 1024):
            mx.eval(m(x[:, i:i + 1024], cache=c).logits[:, -1], [e.state for e in c])
        pre = time.perf_counter() - t
        big = sum(e.nbytes for e in c) / 1e6
        ts = []
        for i in range(2048, 2448):
            t = time.perf_counter(); mx.eval(m(x[:, i:i + 1], cache=c).logits, [e.state for e in c]); ts.append(time.perf_counter() - t)
        ts = ts[50:]
        q = statistics.quantiles(ts, n=4)
        out[label] = dict(prefill_s=round(pre, 3), token_ms=round(1e3 * q[1], 3), q1=round(1e3 * q[0], 3), q3=round(1e3 * q[2], 3), mean_ms=round(1e3 * statistics.mean(ts), 3),
                          peak_mb=round(mx.get_peak_memory() / 1e6, 1), cache_mb_after_prefill=round(big, 2), cache_mb_end=round(sum(e.nbytes for e in c) / 1e6, 2))
    # bfloat16 on Metal: a reply token by token against one pass
    x = ids[:, :500]; c = m.make_cache(); o = [m(x[:, :100], cache=c).logits]
    for i in range(100, 500): o.append(m(x[:, i:i + 1], cache=c).logits); mx.eval(o[-1])
    whole = m(x, cache=m.make_cache()).logits.astype(mx.float32); d = mx.abs(mx.concatenate(o, 1).astype(mx.float32) - whole)
    out["reply_vs_one_pass"] = dict(mean=d.mean().item(), max=d.max().item(), scale=mx.abs(whole).mean().item(),
                                    same_top1=(mx.concatenate(o, 1).argmax(-1) == whole.argmax(-1))[:, 100:].mean().item())
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", default="train"); p.add_argument("--arm"); p.add_argument("--folder"); p.add_argument("--out"); p.add_argument("--what")
    p.add_argument("--reps", type=int, default=3)
    a = p.parse_args()
    if a.arm:
        out = dict(arm=a.arm, what=a.what)
        dict(learn=lambda: train(a.arm, a.folder, out, False), trainer=lambda: train(a.arm, a.folder, out, True),
             step=lambda: step_time(a.arm, a.folder, out), decode=lambda: decode(a.arm, a.folder, out))[a.what]()
        print("RESULT " + json.dumps(out, default=str), flush=True)
        sys.exit(0)
    root = Path(tempfile.mkdtemp())
    save_model(root / "small", config(False)); save_model(root / "big", config(True))
    runs = [("learn", "small", 1), ("trainer", "big", 1), ("step", "big", a.reps)] if a.mode == "train" else [("decode", "big", a.reps)]
    rows, bad = [], 0
    for what, folder, reps in runs:
        for rep in range(reps):
            for arm in (("base", "head") if rep % 2 == 0 else ("head", "base")):
                r = subprocess.run([sys.executable, __file__, "--arm", arm, "--what", what, "--folder", str(root / folder)], capture_output=True, text=True)
                line = next((l for l in r.stdout.splitlines() if l.startswith("RESULT ")), None)
                if line is None:
                    bad += 1; print(f"{what} {arm} FAILED\n{r.stdout[-1500:]}\n{r.stderr[-4000:]}", flush=True); continue
                rows.append(json.loads(line[7:])); print(line, flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(rows, indent=1))
    sys.exit(bool(bad))
