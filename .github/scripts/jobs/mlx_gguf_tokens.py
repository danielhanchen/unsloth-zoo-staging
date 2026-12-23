"""MLX GGUF export keeps the chat control tokens (Apple Silicon).

    python jobs/mlx_gguf_tokens.py [--model unsloth/gemma-3-270m-it]

Exports a LoRA model to q8_0 with and without preserve_sentencepiece_tokenizer_assets (no-op = the
behaviour before unsloth-zoo#4034) and compares token types with a GGUF converted from the Hub files.
"""
from __future__ import annotations

import argparse
import platform
import sys
from pathlib import Path



def vocab(path):
    from gguf import GGUFReader
    f = GGUFReader(str(path)).fields
    toks, types = f["tokenizer.ggml.tokens"], f["tokenizer.ggml.token_type"]
    return [bytes(toks.parts[i]) for i in toks.data], [int(types.parts[i][0]) for i in types.data]


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model")
    p.add_argument("--out", default="outputs/jobs/mlx_gguf_tokens.json")
    a, _ = p.parse_known_args(argv)
    model_name = a.model or "unsloth/gemma-3-270m-it"
    if not (platform.system() == "Darwin" and platform.machine() == "arm64"):
        print("skip: needs Apple Silicon"); sys.exit(3)
    import unsloth
    assert getattr(unsloth, "_IS_MLX", False), "MLX inactive"
    from unsloth import FastLanguageModel
    from unsloth_zoo import llama_cpp as L
    from huggingface_hub import snapshot_download
    import transformers
    print("transformers", transformers.__version__, "zoo", L.__file__, flush=True)
    out = Path(a.out).with_suffix("").resolve(); out.mkdir(parents=True, exist_ok=True)

    def export(tag, load_from=model_name):
        model, tok = FastLanguageModel.from_pretrained(load_from, max_seq_length=256, load_in_4bit=False)
        model = FastLanguageModel.get_peft_model(model, r=8, lora_alpha=8)
        model.save_pretrained_gguf(str(out / tag), tok, quantization_method="q8_0")
        files = sorted((out / tag).rglob("*.gguf")) or sorted(out.glob(f"{tag}*/**/*.gguf"))
        return vocab(files[0])

    real = L.preserve_sentencepiece_tokenizer_assets
    pr = export("pr")
    L.preserve_sentencepiece_tokenizer_assets = lambda *x, **k: None
    try:
        before = export("before")
    finally:
        L.preserve_sentencepiece_tokenizer_assets = real
    hub = snapshot_download(model_name)
    _, conv = L.install_llama_cpp(print_output=False)
    ref_files, _ = L.convert_to_gguf(str(out / "ref"), hub, model_dtype="bf16", quantization_type="q8_0",
                                     converter_location=conv)
    ref = vocab(ref_files[0])
    wrong = lambda v: sum(x != y for x, y in zip(v[1], ref[1])) + abs(len(v[1]) - len(ref[1]))
    ids = [ref[0].index(t) for t in (b"<start_of_turn>", b"<end_of_turn>")]
    row = lambda v: [v[1][i] for i in ids]
    print(f"RESULT before wrong_types={wrong(before)} sot/eot={row(before)}")
    print(f"RESULT pr     wrong_types={wrong(pr)} wrong_tokens={sum(x != y for x, y in zip(pr[0], ref[0]))} sot/eot={row(pr)}")
    print(f"RESULT hub    sot/eot={row(ref)}")
    assert wrong(before) > 0, "VOID: the defect did not reproduce"
    assert wrong(pr) == 0 and pr[0] == ref[0], "control tokens still wrong"
    print("PASS")


if __name__ == "__main__":
    main()
