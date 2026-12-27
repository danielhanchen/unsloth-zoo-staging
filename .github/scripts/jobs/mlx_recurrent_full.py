"""Real Metal: both MLX generate test files in full on head and on main's generate.py, the Qwen3.5 text route by name, and real Mamba-130M rows vs alone."""
import os, subprocess, sys, json
from pathlib import Path
root = Path(subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True).stdout.strip()); os.chdir(root)
os.environ["UNSLOTH_IS_PRESENT"] = "1"
run = lambda *c, **k: subprocess.run(c, capture_output=True, text=True, **k)
REAL = r'''
import sys, os; sys.path.insert(0, os.getcwd())
import mlx.core as mx
from mlx_lm import load
from unsloth_zoo.mlx import generate as G
model, tok = load("state-spaces/mamba-130m-hf")
texts = ["The capital of France is", "Once upon a time, in a small village by the sea, there lived an old fisherman who", "Two plus two is", " ".join(["The quick brown fox jumps over the lazy dog."] * 12)]
rows = [G.GenerationRequest(prompt_token_ids=tok.encode(t), max_tokens=24) for t in texts]
alone = [G.generate_batch(model, tok, [r])[0] for r in rows]
both = G.generate_batch(model, tok, rows)
err = max(abs(a - b) for x, y in zip(both, alone) for a, b in list(zip(x.logprobs, y.logprobs))[:1])
print("REAL mamba-130m rows equal to alone:", sum(a.token_ids == b.token_ids for a, b in zip(both, alone)), "of", len(rows), "first logprob err", round(err, 5))
'''
def tests(tag):
    r = run(sys.executable, "-m", "pytest", "-q", "-o", "addopts=", "-rfE", "-p", "no:cacheprovider", "tests/test_mlx_generate_metal.py", "tests/test_mlx_generate.py")
    bad = sorted({x.split(" - ")[0].split(" ", 1)[1] for x in r.stdout.splitlines() if x.startswith(("FAILED ", "ERROR "))})
    print(f"FULL {tag} | {(r.stdout.strip().splitlines() or ['?'])[-1]}", flush=True)
    q = run(sys.executable, "-m", "pytest", "-q", "-o", "addopts=", "-rs", "tests/test_mlx_generate_metal.py", "-k", "qwen3_5_text_rows or sharing_a_prompt")
    print(f"FULL {tag} qwen3.5 text route + shared prompts | {q.stdout.strip().splitlines()[-1]}", flush=True)
    real = run(sys.executable, "-c", REAL); print(f"FULL {tag} | {([x for x in real.stdout.splitlines() if x.startswith('REAL')] or [real.stderr[-600:]])[0]}", flush=True)
    return set(bad), q.returncode
target = root / "unsloth_zoo/mlx/generate.py"; mine = target.read_bytes()
head, q = tests("head")
run("git", "fetch", "--depth", "1", "origin", "upstream-main"); base = subprocess.run(["git", "show", "FETCH_HEAD:unsloth_zoo/mlx/generate.py"], capture_output=True).stdout
try: target.write_bytes(base); main, _ = tests("main")
finally: target.write_bytes(mine)
for x in sorted(head & main): print("FULL both fail |", x)
for x in sorted(head - main): print("FULL HEAD ONLY FAILS |", x)
print("FULL main only fails |", len(main - head), "| DONE", flush=True)
sys.exit(1 if head - main or q or len(base) < 1000 else 0)
