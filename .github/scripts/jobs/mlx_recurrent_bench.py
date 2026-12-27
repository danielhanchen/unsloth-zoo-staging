"""Recurrent MLX batching on real Metal: the PR's tests on head and on main's generate.py, then three-arm timing in one process.

    python jobs/mlx_recurrent_bench.py [--rounds 5] [--skip-tests] [--lm 0.31.3]
Arms: main (rows padded), all_alone (every recurrent family unpadded), head. Prints BENCH json lines."""
import argparse, json, os, statistics, subprocess, sys, time, types, importlib
from pathlib import Path
p = argparse.ArgumentParser(); p.add_argument("--rounds", type=int, default=5); p.add_argument("--tiny", action="store_true")
p.add_argument("--skip-tests", action="store_true"); p.add_argument("--lm"); p.add_argument("--no-bench", action="store_true"); a, _ = p.parse_known_args()
root = Path(subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True).stdout.strip() or "."); os.chdir(root)
os.environ["UNSLOTH_IS_PRESENT"] = "1"; sys.path.insert(0, str(root))
run = lambda *c: subprocess.run(c, capture_output=True, text=True)
if a.lm: print("BENCH_INSTALL", run(sys.executable, "-m", "pip", "install", "-q", f"mlx-lm=={a.lm}").returncode, flush=True)
import importlib.metadata as md
print("BENCH_VERSIONS", {k: md.version(k) for k in ("mlx", "mlx-lm", "transformers")}, run("sysctl", "-n", "machdep.cpu.brand_string").stdout.strip(), flush=True)
ok = True
if not a.skip_tests:
    def tests(tag, which="rows_of_different_length or recurrent_rows or mask_their_pads"):
        r = run(sys.executable, "-m", "pytest", "-q", "-o", "addopts=", "-rf", "tests/test_mlx_generate_metal.py", "-k", which)
        for line in [x for x in r.stdout.splitlines() if x.startswith("FAILED") or " passed" in x or " failed" in x]: print(f"BENCH_TEST {tag} | {line[:200]}", flush=True)
        return r.returncode
    ok = tests("head") == 0
    target = root / "unsloth_zoo/mlx/generate.py"; mine = target.read_bytes()
    f = run("git", "fetch", "--depth", "1", "origin", "upstream-main"); base = subprocess.run(["git", "show", "FETCH_HEAD:unsloth_zoo/mlx/generate.py"], capture_output=True).stdout
    print("BENCH_BASE fetch rc", f.returncode, "bytes", len(base), "has fix:", b"_pads_reach_state" in base, flush=True)
    try: target.write_bytes(base); base_rc = tests("main", "rows_of_different_length or recurrent_rows")
    finally: target.write_bytes(mine)
    ok = ok and len(base) > 1000 and base_rc == 1
if a.no_bench: print('BENCH_DONE ok =', ok); sys.exit(0 if ok else 1)
import mlx.core as mx
from mlx.utils import tree_map
from unsloth_zoo.mlx import generate as G
reach, masks = G._pads_reach_state, G._masks_pads
def arm(name):
    G._pads_reach_state = (lambda m: False) if name == "main" else reach
    G._masks_pads = (lambda m: False) if name == "all_alone" else masks
M = {
 "lfm2": dict(vocab_size=65536, hidden_size=1024, num_hidden_layers=16, num_attention_heads=16, num_key_value_heads=8, max_position_embeddings=128000, norm_eps=1e-5, conv_bias=False, conv_L_cache=3, block_dim=1024, block_multiple_of=256, block_ffn_dim_multiplier=1.0, block_auto_adjust_ff_dim=True, block_ff_dim=6656, full_attn_idxs=[2, 5, 8, 10, 12, 14]),
 "mamba": dict(vocab_size=50280, hidden_size=768, num_hidden_layers=24, intermediate_size=1536, state_size=16, conv_kernel=4, use_bias=False, use_conv_bias=True, time_step_rank=48),
}
tok = types.SimpleNamespace(eos_token_id=None, decode=lambda ids, **_: "")
for fam, cfg in M.items():
    mod = importlib.import_module(f"mlx_lm.models.{fam}"); mx.random.seed(0)
    model = mod.Model(mod.ModelArgs.from_dict(dict(model_type=fam, **cfg))); model.eval()
    model.update(tree_map(lambda v: v.astype(mx.float16) if mx.issubdtype(v.dtype, mx.floating) else v, model.parameters())); mx.eval(model.parameters())
    def reqs(n, lo, hi, gen=16):
        mx.random.seed(1); lens = mx.random.randint(lo, hi + 1, (n,)).tolist()
        return [G.GenerationRequest(prompt_token_ids=mx.random.randint(1, 5000, (k,)).tolist(), max_tokens=gen) for k in lens]
    D = G.GenerationDefaults(stop_token_ids=(), token_ids_only=True)
    def batch(r): G.generate_batch(model, tok, r, defaults=D)
    def stream(r):
        with G.BatchStream(model, tok, defaults=D) as b:
            for x in r: b.add(x)
            while b.rows_in_flight:
                for _ in b.step(): pass
    cases = {"batch 64 x 20-80": (batch, reqs(64, 20, 80)), "batch 32 x 100-600": (batch, reqs(32, 100, 600)), "batch 32 x 64 equal": (batch, reqs(32, 64, 64)),
             "stream 16 x 20-80": (stream, reqs(16, 20, 80)), "stream 16 x 100-600": (stream, reqs(16, 100, 600))}
    arms = ["main", "head"] + (["all_alone"] if fam == "lfm2" else [])
    for case, (go, rows) in cases.items():
        got = {k: [] for k in arms}; peak = {}
        for r in range(a.rounds + 1):
            for name in (arms if r % 2 else arms[::-1]):
                arm(name); mx.clear_cache(); mx.reset_peak_memory(); held = mx.get_active_memory(); t = time.perf_counter(); go(rows); mx.synchronize(); s = time.perf_counter() - t
                if r: got[name].append(s); peak[name] = round((mx.get_peak_memory() - held) / 1e6)
        print("BENCH", json.dumps(dict(model=fam, case=case, **{k: dict(median=round(statistics.median(v), 3), lo=round(min(v), 3), hi=round(max(v), 3), peak_mb=peak[k]) for k, v in got.items()})), flush=True)
print("BENCH_DONE ok =", ok, flush=True); sys.exit(0 if ok else 1)
