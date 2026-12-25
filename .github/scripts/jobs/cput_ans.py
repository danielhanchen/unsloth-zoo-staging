"""Hook of cput_bench.py: a chat after for_inference. ANS=answers, NEW=tokens each, LONG=1: prompts of about 600 tokens."""
import os, sys, time, json, hashlib, threading, psutil, torch
model.for_inference(); n, new, long = int(os.environ.get("ANS", "10")), int(os.environ.get("NEW", "64")), os.environ.get("LONG") == "1"
Q = ["Why is the sky blue?", "Write a short poem about the sea.", "List three facts about Mars.", "How do I boil an egg?", "What is 17 times 23?",
     "Explain photosynthesis to a child.", "Give me a recipe for pancakes.", "Who wrote Hamlet, and when?", "What does a compiler do?", "Name five rivers in Europe."]
filler = " ".join(f"Note {i}: the train to city {i * 7 % 31} leaves at {i % 24}:{i * 13 % 60:02d}." for i in range(34))
def free(): return round(psutil.virtual_memory().available / 2 ** 30, 2)
A = R["answers"] = []; R["free_before"] = free(); low = [1e9]; stop = [0]
def watch():
    while not stop[0]: low[0] = min(low[0], free()); time.sleep(0.05)
threading.Thread(target=watch, daemon=True).start(); sw = psutil.swap_memory().used
for i in range(n):
    ids = tok((filler + "\n" if long else "") + "### Instruction:\n" + Q[i % 10] + "\n### Response:\n", return_tensors="pt"); low[0] = 1e9
    t = time.perf_counter()
    with torch.no_grad(): o = model.generate(**{k: ids[k] for k in ("input_ids", "attention_mask")}, max_new_tokens=new, min_new_tokens=new, do_sample=False, output_logits=True, return_dict_in_generate=True)
    s = time.perf_counter() - t; L = torch.stack(o.logits).float()[:, 0]
    A.append(dict(s=round(s, 2), prompt=ids["input_ids"].shape[1], free=free(), low=round(low[0], 2), tokens=o.sequences[0, ids["input_ids"].shape[1]:].tolist(), top=[[round(float(v), 4) for v in L[k].topk(2).values] for k in range(L.shape[0])]))
    if os.environ.get("SAVE"): torch.save((o.sequences, L), f"{os.environ['SAVE']}_{i}.pt")
    if os.environ.get("AGAINST") and os.path.exists(f"{os.environ['AGAINST']}_{i}.pt"):
        s0, L0 = torch.load(f"{os.environ['AGAINST']}_{i}.pt"); P0 = ids["input_ids"].shape[1]  # compared up to the first other token
        k = min(int((o.sequences[0] == s0[0]).long().cumprod(0).sum()) - P0 + 1, L.shape[0]); p, q = L0[:k].log_softmax(-1), L[:k].log_softmax(-1); kl = (p.exp() * (p - q)).sum(-1)
        R.setdefault("kls", []).append([float(kl.mean()), float(kl.max()), int((p.argmax(-1) == q.argmax(-1)).sum()), k])
    if os.environ.get("PAUSE") and i < n - 1:  # a person reads the answer and types the next question
        t = time.perf_counter(); done = None; end = t + float(os.environ["PAUSE"])
        while time.perf_counter() < end:
            time.sleep(0.05)
            if done is None and all(x.name != "unsloth-pack-weights" for x in threading.enumerate()): done = round(time.perf_counter() - t, 2)
        A[-1]["packing_s"] = done
stop[0] = 1
try:
    from unsloth_zoo.cpu import dense_decode as dd, fp16_decode as f6, onednn_decode as o1
    R["packs"] = [sum(v[2] is not None for v in dd._KEPT.values()), sorted({v[1] for v in dd._KEPT.values()}), len(f6._PACKS), len(o1._PACKS)]; R["engaged"] = [dd.ENGAGED[0], f6.ENGAGED[0], o1.ENGAGED[0]]
except Exception as e: R["packs"] = repr(e)
if R.get("kls"): R["kl"] = [sum(x[0] * x[3] for x in R["kls"]) / sum(x[3] for x in R["kls"]), max(x[1] for x in R["kls"])]; R["same_top"] = [sum(x[2] for x in R["kls"]), sum(x[3] for x in R["kls"])]
c = [x["s"] for x in A]; R["ans_s"] = {"1": c[0], "3": round(sum(c[:3]), 1), "10": round(sum(c[:10]), 1)} if n >= 10 else {"1": c[0]}
R["swap_gb"] = round((psutil.swap_memory().used - sw) / 2 ** 30, 2); R["peak_rss_gb"] = rss(); R["dtype"] = str(next(model.parameters()).dtype); R["threads"] = torch.get_num_threads()
json.dump(R, open(a.out, "w"), default=str); print("answers", R["ans_s"], c, R["packs"], R.get("kl"), R.get("same_top")); sys.stdout.flush(); os._exit(0)
