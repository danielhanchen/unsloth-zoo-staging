"""Runs jobs/cput_bench.py with the published wheels' dependencies and Unsloth at fixed commits (Colab / other Linux)."""
import os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); pip = lambda *a: subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", *a])
print(subprocess.run("lscpu | head -25; free -g; nproc", shell=True, capture_output=True, text=True).stdout, flush=True)
pip("transformers==5.27.1", "trl==1.20.0", "peft==0.22.0", "bitsandbytes==0.51.0", "gguf", "psutil", "accelerate", "datasets", "unsloth", "unsloth_zoo", "hf_xet")
pip("--no-deps", "--force-reinstall", "https://github.com/unslothai/unsloth/archive/0271788246115bab83dd8415fff3672fcc6d7299.zip", "https://github.com/unslothai/unsloth-zoo/archive/49c1efcecae1e5a184a7c2e34f1bd9cd80ac50d4.zip")
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.exit(subprocess.call([sys.executable, "-u", os.path.join(HERE, "cput_bench.py"), "--arms", open(os.path.join(HERE, "cput_arms.txt")).read().strip().replace("\n", ";"), "--out", "cput_cloud_result.json", "--budget-min", "40"]))
