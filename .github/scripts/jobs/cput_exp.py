# hook of cput_bench: exports. EXP=gguf: q4_k_m GGUF (hash, staging size, time). EXP=push: merged push stopped before the Hub.
# EXP=train2: GRPO, a merged save, a second train().
import hashlib, os, shutil, sys, threading, time, json, torch, psutil
from types import SimpleNamespace
me = psutil.Process(); GB = 1024 ** 3; peak = [0, False]
def watch():
    while not peak[1]: peak[0] = max(peak[0], me.memory_info().rss); time.sleep(0.02)
def run(name, f):
    peak[0], peak[1] = 0, False; before = me.memory_info().rss; th = threading.Thread(target=watch); th.start(); t = time.perf_counter()
    try: out = f()
    finally: peak[1] = True; th.join()
    R[name] = dict(s=round(time.perf_counter() - t, 2), rss_before=round(before / GB, 2), rss_peak=round(peak[0] / GB, 2), rss_after=round(me.memory_info().rss / GB, 2)); return out
size = lambda d: round(sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(d) for f in fs) / GB, 3)
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]
torch.manual_seed(0)
with torch.no_grad():
    for n, q in model.named_parameters():
        if "lora_B" in n: q.normal_(0, 1e-3)
exp = os.environ["EXP"]; tok = trainer.processing_class; base = os.path.join(os.getcwd(), "exp_" + os.path.basename(a.out).split(".")[0]); shutil.rmtree(base, ignore_errors=True)
if exp == "gguf":
    files = run("gguf", lambda: model.save_pretrained_gguf(base, tok, quantization_method=["q4_k_m", "bf16"]))
    R["files"] = {os.path.basename(f): [sha(f), round(os.path.getsize(f) / GB, 3)] for f in files}; R["staging_gb"] = size(os.path.join(base, "merged_16bit")); R["disk"] = size(base)
elif exp == "push":
    from transformers.utils import hub
    def upload(self, folder, repo_id, *x, **k):
        R["pushed"] = {f: sha(os.path.join(folder, f)) for f in sorted(os.listdir(folder)) if f != "README.md"}; return SimpleNamespace(pr_revision=None, repo_url=SimpleNamespace(repo_id=repo_id))
    hub.PushToHubMixin._upload_modified_files = upload
    create = lambda repo_id, **k: SimpleNamespace(repo_id=repo_id)
    if hasattr(hub, "create_repo"): hub.create_repo = create
    if hasattr(hub, "hf_api"): hub.hf_api = lambda *x, **k: SimpleNamespace(create_repo=create)
    hub.create_and_tag_model_card = lambda *x, **k: SimpleNamespace(save=lambda p: None)
    run("push", lambda: model.push_to_hub_merged("me/none"))
else:
    run("train1", trainer.train); run("save", lambda: model.save_pretrained_merged(base, tok)); R["sha"] = sha(os.path.join(base, "model.safetensors"))
    run("train2", trainer.train)
shutil.rmtree(base, ignore_errors=True)
json.dump(R, open(a.out, "w"), default=str); print("Unsloth EXP", {k: R.get(k) for k in ("gguf", "files", "staging_gb", "disk", "push", "train1", "save", "train2")}); sys.stdout.flush(); os._exit(0)
