# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.
"""Shared pieces of the vision jobs (vision_sft, vision_grpo, vision_dpo): --mode lora|qlora|full, image
fixtures with a second image size, and the engagement probes behind the M / C / K cell properties.

Probes (all counts, recorded into the job JSON summary under "probes"):
- gc: Unsloth checkpoint forwards / recomputes per component (language / vision / other) and how many
  forwards offloaded their saved activation to the host (UnslothCheckpointFunction ctx._saved_metadata).
- fused_ce: top-level forwards that returned empty logits (Unsloth fused CE engaged) vs full logits.
- grpo: fused_linear_grpo_loss forward-gradient calls (fused_linear.CALLS["grpo_fwd_grad"]) and route stats.
- dpo: chunked DPO head calls / fallback reasons, and TRL >= 1.15 fused_lm_head forwards.
- block: block-compile layer census (full / split / off per layer) and its install flag.
- compile: graph breaks, unique graphs and recompile reasons (torch._dynamo.convert_frame hook).
"""

MODES = ("lora", "qlora", "full")


def add_mode_arg(p, default="lora"):
    p.add_argument("--mode", choices=MODES, default=default,
                   help="lora: 16-bit base + LoRA; qlora: 4-bit base + LoRA; full: full finetuning (no adapter)")


def load_kwargs(mode):
    return dict(load_in_4bit=mode == "qlora", full_finetuning=mode == "full")


def trainable_fingerprint(model):
    """Like _common.adapter_fingerprint, over every trainable parameter (full finetuning has no adapter)."""
    import _common as c
    return c.adapter_fingerprint(model)


def drawn_images(n, sizes=(224,), seed=0):
    """n coloured-square PIL images; sizes cycles per row so a second size exercises shape changes
    (pattern A, A, B, A, B for two sizes)."""
    from PIL import Image, ImageDraw
    colors = [(220, 40, 40), (40, 160, 60), (40, 80, 220), (230, 200, 40)]
    names = ["red", "green", "blue", "yellow"]
    pattern = [0, 0, 1, 0, 1] if len(sizes) == 2 else list(range(len(sizes)))
    out = []
    for i in range(n):
        size = sizes[pattern[i % len(pattern)] % len(sizes)]
        img = Image.new("RGB", (size, size), (255, 255, 255))
        d = ImageDraw.Draw(img)
        d.rectangle([size // 4, size // 4, 3 * size // 4, 3 * size // 4], fill=colors[(i + seed) % 4])
        d.text((4, 4), str(i % 10), fill=(0, 0, 0))
        out.append((img, names[(i + seed) % 4]))
    return out


def _component(module):
    name = type(module).__name__.lower()
    if any(s in name for s in ("vision", "visual", "siglip", "vit", "clip", "pixtral", "image", "mllamavision")):
        return "vision"
    if any(s in name for s in ("decoderlayer", "textlayer", "languagemodel")):
        return "language"
    return "other:" + type(module).__name__


class Probes:
    def __init__(self, model):
        self.model = model
        self.gc = {}
        self.fused_ce = {"empty_logits": 0, "full_logits": 0, "with_labels": 0}
        self.recompiles = []
        self._undo = []
        self._install_gc()
        self._install_logits_hook()
        self._install_recompile_hook()
        self.grpo0 = self._grpo_calls()

    # -- gradient checkpointing --
    def _install_gc(self):
        try:
            import unsloth_zoo.gradient_checkpointing as g
        except Exception:
            return
        fn = getattr(g, "UnslothCheckpointFunction", None)
        if fn is None:
            return
        orig_f, orig_b = fn.forward, fn.backward
        gc = self.gc

        def comp(run_function):
            owner = getattr(run_function, "__self__", None)
            if owner is None:
                owner = getattr(getattr(run_function, "func", None), "__self__", None)
            return _component(owner) if owner is not None else "fn:" + getattr(run_function, "__name__", "?")

        def forward(ctx, run_function, preserve_rng_state, *args):
            out = orig_f(ctx, run_function, preserve_rng_state, *args)
            d = gc.setdefault(comp(run_function), {"forward": 0, "recompute": 0, "offloaded": 0})
            d["forward"] += 1
            meta = getattr(ctx, "_saved_metadata", None)
            if meta is not None and any(x is not None for x in meta):
                d["offloaded"] += 1
            ctx._w12_comp = comp(run_function)
            return out

        def backward(ctx, *grads):
            d = gc.setdefault(getattr(ctx, "_w12_comp", "?"), {"forward": 0, "recompute": 0, "offloaded": 0})
            d["recompute"] += 1
            return orig_b(ctx, *grads)

        fn.forward, fn.backward = staticmethod(forward), staticmethod(backward)
        self._undo.append(lambda: (setattr(fn, "forward", staticmethod(orig_f)),
                                   setattr(fn, "backward", staticmethod(orig_b))))

    # -- fused CE witness: Unsloth's fused loss returns empty logits --
    def _install_logits_hook(self):
        top = self.model
        stats = self.fused_ce

        def hook(module, args, kwargs, output):
            if kwargs.get("labels") is None:
                return
            stats["with_labels"] += 1
            logits = getattr(output, "logits", None)
            if logits is None or getattr(logits, "numel", lambda: 1)() == 0:
                stats["empty_logits"] += 1
            else:
                stats["full_logits"] += 1
        h = top.register_forward_hook(hook, with_kwargs=True)
        self._undo.append(h.remove)

    def _install_recompile_hook(self):
        try:
            import torch._dynamo.convert_frame as cfm
        except Exception:
            return
        orig = getattr(cfm, "get_and_maybe_log_recompilation_reasons", None)
        if orig is None:
            return
        rec = self.recompiles

        def wrapped(*a, **k):
            r = orig(*a, **k)
            try:
                code = a[1].f_code if len(a) > 1 and hasattr(a[1], "f_code") else None
                where = f"{code.co_name}:{code.co_firstlineno}" if code else "?"
            except Exception:
                where = "?"
            rec.append(f"{where}: {(r[0] if r else 'unknown')[:200]}")
            return r
        cfm.get_and_maybe_log_recompilation_reasons = wrapped
        self._undo.append(lambda: setattr(cfm, "get_and_maybe_log_recompilation_reasons", orig))

    @staticmethod
    def _grpo_calls():
        try:
            import unsloth_zoo.fused_losses.fused_linear as fl
            return dict(fl.CALLS)
        except Exception:
            return {}

    def block_census(self):
        try:
            import unsloth.models._block_compile as M
        except Exception as e:
            return {"error": repr(e)}
        names = {M._OFF: "off", M._FULL: "full", M._SPLIT: "split"}
        out = {"modes": {"full": 0, "split": 0, "off": 0, "unset": 0}, "classes": {}, "forced_float32": None}
        try:
            layers = M._layers(self.model)
        except Exception as e:
            return {"error": repr(e)}
        for layer, _ in layers:
            out["classes"][type(layer).__name__] = bool(getattr(type(layer).forward, M._MARK, False))
            out["modes"][names.get(layer.__dict__.get("_unsloth_block_mode"), "unset")] += 1
            if out["forced_float32"] is None:
                out["forced_float32"] = layer.__dict__.get("_unsloth_forced_float32")
        out["n_layers"] = len(layers)
        out["compiled_classes"] = sum(out["classes"].values())
        # Towers are never in the decoder lists: name every *Layer / *Block class outside them.
        found = {id(layer) for layer, _ in layers}
        tower = {}
        for name, mod in self.model.named_modules():
            cls = type(mod).__name__
            if id(mod) not in found and cls.endswith(("EncoderLayer", "VisionBlock", "VisionLayer", "Block")) \
                    and M._in_tower(name):
                tower[cls] = tower.get(cls, 0) + 1
        out["tower_layers_uncompiled"] = tower
        return out

    def summary(self, trainer=None):
        import _common as c
        calls = self._grpo_calls()
        delta = {k: calls.get(k, 0) - self.grpo0.get(k, 0) for k in calls if calls.get(k, 0) != self.grpo0.get(k, 0)}
        out = {"gc": self.gc, "fused_ce": self.fused_ce, "fused_linear_calls": delta,
               "block": self.block_census(), "compile": c.compile_stats(),
               "recompiles": {"count": len(self.recompiles), "reasons": self.recompiles[:12]}}
        try:
            from unsloth_zoo.rl_replacements import GRPO_FUSED_ROUTE_STATS
            out["grpo_fused_route_stats"] = dict(GRPO_FUSED_ROUTE_STATS)
        except Exception:
            pass
        if trainer is not None:
            for k in ("_unsloth_dpo_chunked_calls", "_unsloth_dpo_chunked_fallbacks"):
                v = trainer.__dict__.get(k)
                if v is not None:
                    out[k.lstrip("_")] = v
        return out

    def close(self):
        for f in reversed(self._undo):
            try:
                f()
            except Exception:
                pass
