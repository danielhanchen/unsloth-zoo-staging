import torch, resource, collections
from unsloth_zoo.cpu import kv_cache, fp16_decode, onednn_decode, trainer as T
F = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_minflt
cnt = collections.Counter(); m = trainer.model
G = kv_cache.GrowableDynamicLayer; u = G.update
def upd(self, k, v, *x, **y):
    a = F(); r = u(self, k, v, *x, **y); cnt["kv faults"] += F() - a; cnt["kv calls"] += 1; return r
G.update = upd
types_ = collections.Counter(); layer0 = [z for z in m.modules() if type(z).__name__ == "Qwen3DecoderLayer"]
for i, l in enumerate(layer0):
    f = l.self_attn.forward
    def fw(*x, _f = f, _l = l, **y):
        a = F(); r = _f(*x, **y)
        if not torch.is_grad_enabled(): cnt["attn faults"] += F() - a; cnt["attn " + type(y.get("past_key_values")).__name__] += 1
        return r
    l.self_attn.forward = fw
    f2 = l.mlp.forward
    def mw(*x, _f = f2, **y):
        a = F(); r = _f(*x, **y)
        if not torch.is_grad_enabled(): cnt["mlp faults"] += F() - a
        return r
    l.mlp.forward = mw
g0 = trainer.model.generate
def gg(*x, **y):
    cnt.clear(); a = F(); e = (fp16_decode.ENGAGED[0], onednn_decode.ENGAGED[0] if hasattr(onednn_decode, "ENGAGED") else 0, kv_cache.ENGAGED[0]); o = g0(*x, **y)
    print("HOOKKV total", F() - a, dict(cnt), "packs", fp16_decode.ENGAGED[0] - e[0], "kv", kv_cache.ENGAGED[0] - e[2], {k: v for k, v in y.items() if not torch.is_tensor(v)}.keys(), "ckpt flags", sum(bool(getattr(q, "gradient_checkpointing", False)) for q in m.modules()), "threads", torch.get_num_threads(), "grad", torch.is_grad_enabled(), "infer", torch.is_inference_mode_enabled(), flush = True)
    return o
trainer.model.generate = gg
