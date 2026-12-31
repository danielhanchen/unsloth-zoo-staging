# SPDX-License-Identifier: AGPL-3.0-only
import argparse, hashlib, json, os, pathlib, shutil, subprocess, sys, tempfile

P = pathlib.Path
trainer_path = P("unsloth_zoo/mlx/trainer.py")
digests = ["cd1adff23af314b45d38dfaae56b4db0624d7afd273cde793f8fa32d55ac841b",
           "0827aafcda8a9d8bb62f915af0b352637ec2021aea71e14535fe96c7cc62dae4"]

def arm(root, head):
    sys.path.insert(0, str(root))
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from mlx_lm.tuner.lora import LoRALinear
    from mlx_vlm.models.phi4mm.phi4mm import Model
    from mlx_vlm.models.phi4mm.config import ModelConfig, VisionConfig
    from unsloth_zoo.mlx import trainer as t, compile as mc
    assert P(t.__file__).resolve() == root / trainer_path
    assert hashlib.sha256(P(t.__file__).read_bytes()).hexdigest() == digests[head]
    print("ARM", head, t.__file__, mx.__version__, mx.default_device(), flush=True)
    mc._install_phi4_multimodal_patches()
    def run(native, mode, case, held=True):
        mx.random.seed(4793)
        config = ModelConfig(vocab_size=32, hidden_size=16, num_hidden_layers=1, intermediate_size=32,
             num_attention_heads=2, num_key_value_heads=1, mm_hidden_size=16, pad_token_id=0,
             vision_config=VisionConfig(hidden_size=16,intermediate_size=32,num_hidden_layers=1,
                                        num_attention_heads=2,image_size=8,patch_size=4),
             audio_processor={"config": dict(attention_dim=16,attention_heads=2,num_blocks=1,
                               linear_units=32,conv_channels=16)})
        m = Model(config)
        if not native:
            m._config = {"model_type": "phi4mm"}
        attn = m.language_model.model.layers[0].self_attn
        key = "language_model.model.layers.0.self_attn.o_proj.weight"
        m._base_weights = {key: attn.o_proj.weight} if held else {}
        m._vision_lora_a = {key: mx.random.normal((2,16))}
        m._vision_lora_b = {key: mx.random.normal((16,2))}
        m._vision_lora_scale = 0.5
        m._speech_lora_a, m._speech_lora_b = m._vision_lora_a, m._vision_lora_b
        m._speech_lora_scale = -0.5
        m.apply_vision_lora()
        m.freeze()
        attn.o_proj = LoRALinear.from_base(attn.o_proj, r=2, dropout=0.0)
        tr = object.__new__(t.MLXTrainer)
        tr.model, tr.args = m, None
        decision = tr._training_compile_decision(m,policy=mc.MLXVLMCompilePolicy(mode=mode))
        print("policy",native,mode,case,held,decision.enabled,decision.reason,flush=True)
        assert decision.enabled == (mode != "eager" and not (head and held))
        calls = []
        def step(ids, img=None):
            calls.append(img is not None)
            def loss():
                out = m(ids,pixel_values=img,cached_image_features=img)
                return nn.losses.cross_entropy(out.logits[:,-1,:],mx.array([7])).mean()
            value, grad = nn.value_and_grad(m,loss)()
            return value, mx.sqrt(sum((g*g).sum() for _,g in tree_flatten(grad)))
        state = [t.live_state(m), mx.random.state]
        fn = t.compile_step(step,m,inputs=state,outputs=state) if decision.enabled else step
        image = (mx.array([[1,-200,3,4]]), mx.random.normal((1,1,16)))
        text = (mx.array([[1,2,3,4]]),)
        vals = []
        for c in case:
            if c == "A":
                m.set_modality(has_audio=True)
                mx.eval(m.state)
                continue
            loss, norm = (step if c == "E" else fn)(*(image if c=="I" else text))
            mx.eval(loss,norm,m.state)
            vals.append((loss.item(),norm.item()))
        print("result",case,vals,"python calls",len(calls),flush=True)
        assert all(0 < v < 1e4 and 0 < g < 1e4 for v,g in vals)
        return vals
    records = []
    for case in ("ITIT","IEI","IAI","III"):
        for native in (True, False):
            eager = run(native,"eager",case)
            result = run(native,"best_effort",case)
            delta = max(abs(a-b) for x,y in zip(eager,result) for a,b in zip(x,y))
            print("DELTA",case,native,delta,flush=True)
            assert (delta < 1e-4) == bool(head or case == "III")
            records.append([case,native,eager,result])
    stable = run(True,"best_effort","ITIT",False)
    ref = run(True,"eager","ITIT",False)
    assert max(abs(a-b) for x,y in zip(stable,ref) for a,b in zip(x,y)) < 1e-4
    try:
        run(False,"strict","III")
    except ValueError as e:
        print(e)
        assert head and "switches decoder weights" in str(e)
    else:
        assert not head
    return records

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm",type=int)
    parser.add_argument("--out",required=True)
    parser.add_argument("--root",type=P,default=P.cwd())
    args = parser.parse_args()
    if args.arm is not None:
        result = arm(args.root.resolve(),args.arm)
    else:
        with tempfile.TemporaryDirectory(dir=P.cwd()) as td:
            base = P(td)
            shutil.copytree(args.root/"unsloth_zoo_downloads",base/"unsloth_zoo_downloads")
            shutil.copytree(args.root/"unsloth_zoo",base/"unsloth_zoo",ignore=shutil.ignore_patterns("__pycache__"))
            path = base/trainer_path
            path.write_text(path.read_text().replace("    _get_model_config,\n","")
                .replace("_config_get(_get_model_config(self.model),", '_config_get(getattr(self.model, "_config", None),')
                .replace("switching = self._switches_modality()", "switching = self.preference_kind and self._switches_modality()"))
            result = {}
            for i,tree in enumerate((base,args.root)):
                out = base/f"arm{i}.json"
                subprocess.run([sys.executable,__file__,"--root",str(tree),"--arm",str(i),"--out",str(out)],check=True)
                result[str(i)] = json.loads(out.read_text())
    P(args.out).write_text(json.dumps(result))
