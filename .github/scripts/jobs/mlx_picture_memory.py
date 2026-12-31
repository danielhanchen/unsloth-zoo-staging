"""Vision training on a Mac, merge base against head: losses, weights, memory, time to the first step.
Parent: runs each (tree, scenario) in a new process. Child: `--child tree scenario out`."""
from __future__ import annotations
import argparse, ctypes, hashlib, io, json, os, platform, subprocess, sys, time

REPO = "https://github.com/unslothai/unsloth-zoo"
MODELS = {"qwen3.5": "mlx-community/Qwen3.5-0.8B-4bit", "smolvlm": "mlx-community/SmolVLM-256M-Instruct-4bit",
          "qwen2.5-vl": "mlx-community/Qwen2.5-VL-3B-Instruct-4bit", "gemma3": "mlx-community/gemma-3-4b-it-4bit",
          "gemma4": "mlx-community/gemma-4-e2b-it-4bit"}


def footprint():
    """(now, highest) physical footprint in MB, what Activity Monitor shows."""
    if sys.platform != "darwin":
        import resource
        return 0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    buf = (ctypes.c_uint64 * 64)()
    ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage(os.getpid(), 4, ctypes.byref(buf))
    return buf[2 + 7] / 1e6, buf[2 + 28] / 1e6


def pictures(count, size, mode="JPEG"):
    import numpy as np
    from PIL import Image
    rows = []
    for i in range(count):
        small = np.random.RandomState(i).randint(0, 255, (24, 32, 3), dtype=np.uint8)
        data = io.BytesIO()
        Image.fromarray(small).resize(size if i % 2 else size[::-1], Image.BICUBIC).save(data, mode, quality=85)
        rows.append({"bytes": data.getvalue(), "path": None})
    return rows


def dataset(count, size):
    import datasets
    said = ["a red house", "two small birds on a wire", "a river", "some food on a table and a glass"]
    return datasets.Dataset.from_dict(
        {"messages": [[{"role": "user", "content": [{"type": "image", "text": None}, {"type": "text", "text": "What is this?"}]},
                       {"role": "assistant", "content": [{"type": "text", "text": f"{said[i % 4]} {i}"}]}] for i in range(count)],
         "images": [[p] for p in pictures(count, size)]},
        features=datasets.Features({
            "messages": [{"role": datasets.Value("string"),
                          "content": [{"type": datasets.Value("string"), "text": datasets.Value("string")}]}],
            "images": [datasets.Image()]}))


def child(tree, scenario, out):
    import numpy as np
    import mlx.core as mx
    from mlx.utils import tree_flatten
    import unsloth_zoo.mlx.utils as U
    from unsloth_zoo.mlx.trainer import MLXTrainer, MLXTrainingConfig
    assert os.path.realpath(U.__file__).startswith(os.path.realpath(tree) + os.sep), U.__file__
    from PIL import Image
    kind, _, arg = scenario.partition(":")
    res = {"file": U.__file__}
    if kind == "plan":  # how much later the first step comes
        count, w, h = map(int, arg.split("x"))
        sys.path.insert(0, os.path.join(os.environ["TESTS_FROM"], "tests"))
        import test_mlx_batching_and_decay as M
        ds, proc = dataset(count, (w, h)), M._tiny_qwen_processor()
        conf = {"image_token_id": M._QWEN_IDS["<|image_pad|>"]}
        U._create_vlm_batch_plan(ds.select(range(4)), proc, conf, 2, 128, image_size=512)
        t = time.perf_counter()
        plan = U._create_vlm_batch_plan(ds, proc, conf, 2, 128, image_size=512)
        res["plan_s"] = time.perf_counter() - t
        res["footprint_mb"] = footprint()[0]
        h, t = hashlib.sha256(), time.perf_counter()
        for batch in plan:
            for key in sorted(batch):
                if hasattr(batch[key], "shape"): h.update(np.array(batch[key]).tobytes())
        res["batches_s"], res["batches"] = time.perf_counter() - t, h.hexdigest()[:16]
        res["highest_mb"] = footprint()[1]
        json.dump(res, open(out, "w")); return
    seen, first = [], [None]
    init = U.FiniteVLMBatchPlan.__init__
    def spy(self, *a, **k):
        init(self, *a, **k)
        for r in filter(None, self.rows):
            U._map_vlm_row(r.item, lambda v: seen.append(v.size) or v if isinstance(v, Image.Image) else v)
    U.FiniteVLMBatchPlan.__init__ = spy
    if kind == "short":  # more pictures than memory
        count = int(arg)
        sys.path.insert(0, os.path.join(os.environ["TESTS_FROM"], "tests"))
        import test_mlx_batching_and_decay as M
        mx.random.seed(0)
        model, proc = M._tiny_qwen_model(), M._tiny_qwen_processor()
        ds, more = dataset(count, (3024, 4032)), dict(max_steps=count // 2, image_size=None, per_device_train_batch_size=2)
    else:
        from unsloth_zoo.mlx.loader import FastMLXModel
        mx.random.seed(0)
        model, proc = FastMLXModel.from_pretrained(MODELS[arg], max_seq_length=2048, load_in_4bit=True, random_state=3407)
        model = FastMLXModel.get_peft_model(model, r=8, lora_alpha=8, random_state=3407)
        ds, more = dataset(6, (1600, 1200)), dict(max_steps=int(os.environ.get("STEPS", 4)), image_size=None, per_device_train_batch_size=1)
    mx.random.seed(0); np.random.seed(0)
    trainer = MLXTrainer(model=model, tokenizer=proc, processor=proc, train_dataset=ds, args=MLXTrainingConfig(
        gradient_accumulation_steps=1, logging_steps=1, learning_rate=1e-3, max_seq_length=2048, seed=3407, report_to="none",
        output_dir=out + ".dir", **more))
    start = time.perf_counter()
    trainer.add_step_callback(lambda *a, **k: first.__setitem__(0, first[0] or time.perf_counter() - start))
    trainer.train()
    h = hashlib.sha256()
    for name, w in sorted(tree_flatten(model.trainable_parameters())): h.update(name.encode() + np.array(w.astype(mx.float32)).tobytes())
    res.update(losses=trainer._train_loss_history, weights=h.hexdigest()[:16], sizes=sorted(set(seen))[:4], first_step_s=first[0],
               total_s=time.perf_counter() - start, highest_mb=footprint()[1])
    json.dump(res, open(out, "w"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--child", nargs=3); ap.add_argument("--out"); ap.add_argument("--base"); ap.add_argument("--base-tree")
    ap.add_argument("--scenarios", default="model:smolvlm"); ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--child-timeout", type=int, default=1500)
    a = ap.parse_args()
    if a.child: return child(*a.child)
    head = os.getcwd(); base = a.base_tree or os.path.join(os.path.dirname(head), "zoo_base")
    if not os.path.isdir(base):
        subprocess.run(["git", "init", "-q", base], check=True)
        subprocess.run(["git", "-C", base, "fetch", "-q", "--depth", "1", REPO, a.base], check=True)
        subprocess.run(["git", "-C", base, "checkout", "-q", "FETCH_HEAD"], check=True)
    runs, ok = [], True
    for scenario in a.scenarios.split(","):
        got = {"base": [], "head": []}
        for r in range(a.rounds):
            for arm in ("base", "head") if r % 2 == 0 else ("head", "base"):
                tree = base if arm == "base" else head
                out = os.path.abspath(f"child_{arm}_{r}.json")
                if os.path.exists(out): os.remove(out)
                env = {**os.environ, "PYTHONPATH": tree, "TESTS_FROM": head}
                t = time.time()
                log = open("child.log", "w")
                try: code = subprocess.run([sys.executable, os.path.abspath(__file__), "--child", tree, scenario, out], env=env,
                                           stdout=log, stderr=subprocess.STDOUT, timeout=a.child_timeout, cwd=os.path.dirname(head)).returncode
                except subprocess.TimeoutExpired: code = "timeout"
                res = json.load(open(out)) if code == 0 and os.path.exists(out) else {"failed": code, "tail": open("child.log", errors="replace").read()[-1500:]}
                res["wall_s"] = time.time() - t
                got[arm].append(res); runs.append({"scenario": scenario, "arm": arm, "round": r, **res})
                print("ROW", json.dumps(runs[-1]), flush=True)
        same = [(x.get("losses"), x.get("weights"), x.get("batches")) for x in got["base"] + got["head"] if "failed" not in x]
        good = len(same) == 2 * a.rounds and len(set(map(json.dumps, same))) == 1
        ok &= good
        print(f"SCENARIO {scenario}: {'SAME bit by bit' if good else 'NOT SAME or failed'}", flush=True)
    json.dump({"job": "mlx_picture_memory", "platform": platform.platform(), "runs": runs, "passed": ok}, open(a.out, "w"), indent=1)
    print("JOB_RESULT", json.dumps({"passed": ok}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
