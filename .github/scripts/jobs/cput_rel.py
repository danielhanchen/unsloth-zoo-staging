"""Which computers load a model with the released wheel: installs it as a user does and loads / trains a tiny model."""
import argparse, json, os, platform, subprocess, sys, time
p = argparse.ArgumentParser(); p.add_argument("--out", required=True); p.add_argument("--version", default="2026.12.16"); p.add_argument("--control", default="2026.12.15"); p.add_argument("--tiny", action="store_true")
a = p.parse_args(); a.out = os.path.abspath(a.out)
PROBE = r'''
import json, sys, traceback, platform
R = {"python": platform.python_version(), "py_machine": platform.machine()}
def done():
    print("PROBE " + json.dumps(R), flush = True); sys.exit(0)
import importlib.util as u
R["triton"], R["mlx"] = u.find_spec("triton") is not None, u.find_spec("mlx") is not None
try:
    import unsloth
    R["version"], R["mlx_route"], R["cpu_route"] = unsloth.__version__, bool(getattr(unsloth, "_IS_MLX", False)), bool(getattr(unsloth, "_IS_CPU_BACKEND", False))
except BaseException as e:
    R["import"] = repr(e)[:400]; done()
from unsloth import FastLanguageModel
MODEL = "trl-internal-testing/tiny-Qwen3ForCausalLM"
try:
    model, tok = FastLanguageModel.from_pretrained(MODEL, max_seq_length = 64, load_in_4bit = False)
    R["load"] = "ok"
except BaseException as e:
    R["load"] = repr(e)[:400]; R["tail"] = traceback.format_exc()[-900:]; done()
if R["mlx_route"]: done()
try:
    model = FastLanguageModel.get_peft_model(model, r = 4)
    import trl; from datasets import Dataset
    R["trainer_from"] = trl.DPOTrainer.__init__.__module__
    ds = Dataset.from_list([dict(prompt = "a b", chosen = " c d", rejected = " e f")] * 4)
    t = trl.DPOTrainer(model = model, args = trl.DPOConfig(output_dir = "o", max_steps = 1, report_to = "none", save_strategy = "no", per_device_train_batch_size = 2), train_dataset = ds, processing_class = tok)
    R["fp16"], R["bf16"] = bool(t.args.fp16), bool(t.args.bf16)
    t.train(); R["dpo"] = [h.get("loss") for h in t.state.log_history if "loss" in h]
except BaseException as e:
    R["dpo"] = repr(e)[:400]
done()
'''
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
RES = {"job": "cput_rel", "system": platform.platform(), "machine": platform.machine(), "installs": {}, "probes": {}, "passed": True}
root = os.path.abspath("cput_rel"); os.makedirs(root, exist_ok=True); open(os.path.join(root, "cput_probe.py"), "w").write(PROBE)
def sh(cmd, env=None, t=1500):
    print("$", " ".join(cmd), flush=True)
    try: r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", cwd=root, env={**{k: v for k, v in os.environ.items() if not k.startswith("UNSLOTH_")}, "PYTHONUTF8": "1", **(env or {})}, timeout=t)
    except subprocess.TimeoutExpired as e: return 124, str(e.stdout)[-1500:]
    print(r.stdout[-1800:], flush=True); return r.returncode, r.stdout
def save(): json.dump(RES, open(a.out, "w"), indent=1)
sh([sys.executable, "-m", "pip", "install", "-q", "uv"]); UV = [sys.executable, "-m", "uv"]
def env(name, version, python="3.12", extra=()):
    d = os.path.join(root, name); rc, o = sh(UV + ["venv", "-q", "--python", python, d])
    py = os.path.join(d, *(("Scripts", "python.exe") if os.name == "nt" else ("bin", "python")))
    rc, o = sh(UV + ["pip", "install", "--python", py, f"unsloth=={version}", *extra])
    RES["installs"][name] = {"rc": rc, "tail": o[-1200:] if rc else ""}
    if rc == 0:
        rc2, l = sh(UV + ["pip", "list", "--python", py]); RES["installs"][name]["pkgs"] = [x for x in l.splitlines() if x.split(" ")[0] in ("torch", "triton", "triton-windows", "triton_windows", "mlx", "unsloth", "unsloth-zoo", "transformers", "trl", "bitsandbytes", "pyarrow")]
    save(); return py if rc == 0 else None
def probe(name, py, **e):
    if not py: return
    clean = {k: "" for k in ("PYTHONPATH",)}
    rc, o = sh([py, "cput_probe.py"], {**clean, **e}); l = [x for x in o.splitlines() if x.startswith("PROBE ")]
    RES["probes"][name] = json.loads(l[-1][6:]) if l else {"rc": rc, "tail": o[-1500:]}
    print("==", name, RES["probes"][name], flush=True); save()
CPU = {"UNSLOTH_FORCE_CPU": "1", "UNSLOTH_FORCE_GPU_PATH": "1"}
if sys.platform == "darwin":
    py = env("released", a.version); probe("mac default", py); probe("mac forced CPU route", py, **CPU)
    if py: sh(UV + ["pip", "uninstall", "--python", py, "mlx", "mlx-lm", "mlx-vlm"]); probe("mac without mlx", py)
    c = env("control", a.control); probe("mac forced CPU route, " + a.control, c, **CPU)
    open(os.path.join(root, "r.in"), "w").write(f"unsloth=={a.version}\n")
    rc, o = sh(UV + ["pip", "compile", "-q", "r.in", "--python-platform", "x86_64-apple-darwin", "--python-version", "3.12"]); RES["installs"]["Intel Mac resolve"] = {"rc": rc, "tail": o[-900:]}
elif os.name == "nt":
    arm = platform.machine().upper() == "ARM64"
    if False:
        py = env("native", a.version, "cpython-3.12-windows-aarch64")
        if not py:
            py = env("native_wheelhouse", a.version, "cpython-3.12-windows-aarch64", ["--find-links", "https://github.com/unslothai/unsloth/releases/expanded_assets/Windows-ARM64"])
        probe("windows ARM64 python", py)
        c = env("native_control", a.control, "cpython-3.12-windows-aarch64", ["--find-links", "https://github.com/unslothai/unsloth/releases/expanded_assets/Windows-ARM64"]); probe("windows ARM64 python, " + a.control, c)
    py = env("x64", a.version, "cpython-3.12-windows-x86_64", [])
    if not py: py = env("x64_cpu", a.version, "cpython-3.12-windows-x86_64", ["--torch-backend", "cpu"])
    probe("windows x64 python", py)
    c = env("x64_control", a.control, "cpython-3.12-windows-x86_64", ["--torch-backend", "cpu"]) if arm else None; probe("windows x64 python, " + a.control, c)
    if py: sh(UV + ["pip", "uninstall", "--python", py, "triton-windows"]); probe("windows x64 python without triton", py)
else:
    py = env("released", a.version, "3.12", ["--torch-backend", "cpu"]); probe("linux default", py)
    if py: sh(UV + ["pip", "uninstall", "--python", py, "triton"]); probe("linux without triton", py)
    c = env("control", a.control, "3.12", ["--torch-backend", "cpu"]); probe("linux default, " + a.control, c)
    if c: sh(UV + ["pip", "uninstall", "--python", c, "triton"]); probe("linux without triton, " + a.control, c)
save()
