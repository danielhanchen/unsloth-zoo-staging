"""Hook of cput_bench.py: what evaluate() spends its time on, beside a training step on batches of the same size."""
import os, sys, time, json, collections, statistics, torch, psutil, threading
from torch.profiler import profile, ProfilerActivity
ev = trainer.train_dataset.select(range(8)); trainer.args.per_device_eval_batch_size = a.bs
def run(n, f, prof=False):
    low = [psutil.virtual_memory().available]; stop = [0]
    def w():
        while not stop[0]: low[0] = min(low[0], psutil.virtual_memory().available); time.sleep(0.05)
    f0 = psutil.virtual_memory().available; threading.Thread(target=w, daemon=True).start(); t = time.perf_counter()
    if prof:
        with profile(activities=[ProfilerActivity.CPU], record_shapes=True) as p: r = f()
    else: r = f()
    s = time.perf_counter() - t; stop[0] = 1; time.sleep(0.1)
    R.setdefault("ev", []).append(dict(what=n, s=round(s, 2), used_gb=round((f0 - low[0]) / 2 ** 30, 2)))
    if prof:
        c = collections.Counter(); shapes = collections.Counter()
        for e in p.events():
            if e.name.startswith("ProfilerStep"): continue
            chain = []; q = e
            while q is not None: chain.append(q.name); q = q.cpu_parent
            c[e.name] += e.self_cpu_time_total / 1e6; shapes[(e.name, str(e.input_shapes)[:90])] += e.self_cpu_time_total / 1e6
        R["ev"][-1].update(top=[(k, round(v, 2)) for k, v in c.most_common(16)], shapes=[(*k, round(v, 2)) for k, v in shapes.most_common(24)])
    return r
import cProfile, pstats
def cp(f):
    q = cProfile.Profile(); q.enable(); r = f(); q.disable(); st = pstats.Stats(q).stats
    R["py"] = [(f"{k[0].split('/')[-1]}:{k[1]} {k[2]}", v[1], round(v[2], 2), round(v[3], 2)) for k, v in sorted(st.items(), key=lambda x: -x[1][3])[:70] if v[3] > 0.3]; return r
trainer.args.max_steps = a.steps; run("train %d steps" % a.steps, trainer.train); 
h = [x for x in trainer.state.log_history if "loss" in x]
run("evaluate 8 rows", lambda: trainer.evaluate(ev)); run("evaluate again", lambda: trainer.evaluate(ev))
R["metrics"] = trainer.evaluate(ev)
run("evaluate, profiled", lambda: trainer.evaluate(ev), True); cp(lambda: trainer.evaluate(ev))
trainer.args.prediction_loss_only = True; run("evaluate, loss only", lambda: trainer.evaluate(ev))
R["peak_rss_gb"] = rss(); json.dump(R, open(a.out, "w"), default=str); print(R["ev"][:3]); sys.stdout.flush(); os._exit(0)
