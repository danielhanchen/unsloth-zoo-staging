# SPDX-License-Identifier: AGPL-3.0-or-later
import argparse
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory

root = Path.cwd()
base = "0484de0e2e3da0424026abea52008508b0a01646"

def child(arm):
    sys.path.insert(0, str(root))
    import mlx.core as mx
    import pytest
    from unsloth_zoo.mlx import distill
    assert Path(distill.__file__).resolve().is_relative_to(root)
    print(arm, distill.__file__, mx.default_device(), flush=True)
    if arm == "base":
        with pytest.raises(ValueError, match="Only off-policy KD") as e:
            distill.validate_gkd_config(0.5, 1.0, 0.5)
        print(e.value)
        return
    distill.validate_gkd_config(0.5, 1.0, 0.5)
    t = runpy.run_path("tests/test_mlx_distill_metal.py")
    for kind in ["sft", "gkd", "seq_kd", "distillation"]:
        with TemporaryDirectory(dir=root) as d, pytest.MonkeyPatch.context() as m:
            t["test_sampled_distillation_trains_on_its_own_completions"](Path(d), m, kind)
        print("PASS", kind, flush=True)
    teacher = t["_lora_llama"]().eval()
    from unsloth_zoo.mlx.grpo import GRPOSampling
    for i in range(3, 60):
        eos = int(mx.argmax(teacher(mx.array([[1, i]]))[0, -1]).item())
        if eos not in (0, 2):
            break
    assert eos not in (0, 2)
    teacher._config = {"eos_token_id": [eos]}
    spec = distill.GKDSpec(0.5, 1., 0., GRPOSampling(max_tokens=4, top_k=1), seq_kd=True)
    sample = distill.make_gkd_on_policy_sampler(None, t["_TOKENIZER"], spec,
                                               teacher_of=distill.teacher_context(teacher, None))
    batch = (mx.array([[1, i, 2]]), mx.array([[0, 3]]), mx.array([[-100, -100, 2]]))
    out, sampled = sample(batch, 0)
    print("teacher EOS", eos, "labels", out[2].tolist(), flush=True)
    assert sampled and out[2].tolist() == [[-100, -100, eos]]

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm")
    parser.add_argument("--out")
    args = parser.parse_args()
    if args.arm:
        child(args.arm)
    else:
        with TemporaryDirectory(dir=root.parent) as d:
            tree = Path(d) / "merge_base"
            if subprocess.run(["git", "cat-file", "-e", base]).returncode:
                subprocess.run(["git", "fetch", "--depth=1", "origin", base], check=True)
            subprocess.run(["git", "worktree", "add", "--detach", tree, base], check=True)
            try:
                for name, path in (("base", tree), ("head", root)):
                    subprocess.run([sys.executable, "-u", Path(__file__).resolve(), "--arm", name],
                                   check=True, cwd=path, env=dict(os.environ, UNSLOTH_IS_PRESENT="1",
                                                               UNSLOTH_ZOO_DISABLE_GPU_INIT="1"))
            finally:
                subprocess.run(["git", "worktree", "remove", tree], check=True)
        Path(args.out).write_text(json.dumps({"base":base, "sampled_training_modes":4, "teacher_eos":True}))
