import sys
import importlib.util, tempfile, json, itertools, torch
from pathlib import Path
from safetensors.torch import save_file,load_file

spec = importlib.util.spec_from_file_location('interop', 'unsloth_zoo/mlx/peft_interop.py')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
print(mod.__file__,mod._tensor_backend()[0])
torch.manual_seed(13)
p = 'model.layers.0.'
model_type = 'granitemoehybrid'
cfg = dict(model_type=model_type,num_local_experts=0,num_hidden_layers=1)
count = 0
for r, s, trained, targets in itertools.product([1,3], [1,4], ['zeros','one','all'], ['both','gate','up']):
    with tempfile.TemporaryDirectory() as d:
        root=Path(d)
        src = root/'src'
        src.mkdir()
        w = {}
        for leaf, m, n, rank in [('gate',8,12,r), ('up',8,12,s), ('down',12,8,2)]:
            if targets not in ('both',leaf) and leaf!='down':
                continue
            path = p+'mlp.'+leaf+'_proj.'
            w[path+'lora_a']=torch.randn(m,rank)
            b=torch.zeros(rank,n)
            if trained=='all' or trained=='one' and leaf=='gate':
                b[0] = torch.randn(n)
            w[path+'lora_b']=b
        save_file(w, src/mod.MLX_WEIGHTS_FILE)
        (src/'adapter_config.json').write_text('{"lora_parameters":{"scale":2.0}}')
        mod.convert_mlx_dir_to_peft(src, root/'peft', model_type=model_type)
        assert any('shared_mlp.input_linear' in k for k in load_file(root/'peft'/mod.PEFT_WEIGHTS_FILE))
        mod.convert_peft_dir_to_mlx(root/'peft', root/'back', cfg)
        back = load_file(root/'back'/mod.MLX_WEIGHTS_FILE)
        assert set(back) == set(w)
        assert all(torch.equal(back[k],v) for k,v in w.items())
        count+=1
print('exact round trips',count)
for r in [1,4]:
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        a=torch.randn(r,8)
        b=torch.zeros(24,r)
        b[:,0] = torch.randn(24)
        key='base_model.model.'+p+'shared_mlp.input_linear.'
        save_file({key+'lora_A.weight':a,key+'lora_B.weight':b},root/mod.PEFT_WEIGHTS_FILE)
        (root/'adapter_config.json').write_text(json.dumps(dict(peft_type='LORA',r=r,lora_alpha=2*r)))
        mod.convert_peft_dir_to_mlx(root,root/'dense',cfg)
        mod.convert_peft_dir_to_mlx(root,root/'moe',dict(cfg,num_local_experts=4))
        dense=load_file(root/'dense'/mod.MLX_WEIGHTS_FILE)
        moe=load_file(root/'moe'/mod.MLX_WEIGHTS_FILE)
        assert len(dense)==4 and len(moe)==2
        assert torch.equal(moe[p+'shared_mlp.input_linear.lora_a'],a.T)
        assert torch.equal(dense[p+'mlp.up_proj.lora_a'],a.T)
        assert torch.equal(dense[p+'mlp.gate_proj.lora_b'],b[:12].T)
print('sparse external PEFT, dense/MoE passed')
assert count == 36
Path(sys.argv[-1]).write_text(json.dumps(dict(exact=count, sparse=True)),encoding="utf-8")
