# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""A text model never imports timm; whichever way timm or Gemma 3n comes in later, their patches are there first."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("transformers.models.gemma3n")

ROOT = Path(__file__).resolve().parents[1]

# The parts of timm that the patches touch, so the test runs without timm and the same with every version of it.
FAKE_TIMM = {
    "timm/__init__.py": "__version__ = '1.0.0'\nfrom . import layers, models, data\n",
    "timm/data/__init__.py": "class ImageNetInfo: pass\ndef infer_imagenet_subset(*args): return None\n",
    "timm/layers/__init__.py": "from .norm import RmsNorm2d\nfrom .norm_act import BatchNormAct2d\n",
    "timm/layers/fast_norm.py": "def is_fast_norm(): return True\ndef rms_norm2d(x, *args): return x\n",
    "timm/layers/norm.py": "import torch\nfrom .fast_norm import rms_norm2d\nclass RmsNorm2d(torch.nn.Module): pass\n",
    "timm/layers/norm_act.py": "import torch\nclass BatchNormAct2d(torch.nn.Module):\n    def forward(self, x): return x\n",
    "timm/models/__init__.py": "from . import _efficientnet_blocks\n",
    "timm/models/_efficientnet_blocks.py": (
        "import torch.nn as nn\nclass ConvNormAct(nn.Module):\n    def forward(self, x): return x\n"
    ),
    # transformers 4 looks for the installed distribution.
    "timm-1.0.0.dist-info/METADATA": "Metadata-Version: 2.1\nName: timm\nVersion: 1.0.0\n",
}

SCRIPT = """
import importlib, inspect, json, sys
root, fake = sys.argv[1:3]
sys.path[:0] = [root, fake]
import unsloth_zoo, transformers.models.llama.modeling_llama
from unsloth_zoo import compiler
from unsloth_zoo.temporary_patches import TEMPORARY_PATCHES
assert unsloth_zoo.__file__.startswith(root), unsloth_zoo.__file__
G = "transformers.models.gemma3n.modeling_gemma3n"

def text_model_load():
    for patch in TEMPORARY_PATCHES:
        try: patch(**({"phase": "init"} if "phase" in inspect.signature(patch).parameters else {}))
        except Exception: pass
    compiler.compile_timm_models(False, {})

out = {}
text_model_load()
text_model_load()
out["text"] = [name for name in ("timm", G) if name in sys.modules]

def gemma3n():
    module = importlib.import_module(G)
    out["gemma3n"] = dict(
        kv = hasattr(module.Gemma3nTextAttention.forward, "_unsloth_gemma3n_kv_sharing"),
        per_layer = hasattr(module.Gemma3nTextModel.project_per_layer_inputs, "_unsloth_slices"),
        mask = "unsloth" in inspect.unwrap(module.Gemma3nModel.get_placeholder_mask).__module__,
    )

def from_import():
    from timm.layers.norm import rms_norm2d
    assert rms_norm2d is compiler.rms_norm2d

def remote_code():
    exec(compile("import torch\\nfrom timm.models import _efficientnet_blocks", "modeling_remote.py", "exec"), {})

ways = dict(
    gemma3n_config = gemma3n,
    plain = lambda: importlib.import_module("timm"),
    submodule = lambda: importlib.import_module("timm.models._efficientnet_blocks"),
    from_import = from_import,
    remote_code = remote_code,
)
for way, use in ways.items():
    use()
    timm = sys.modules["timm"]
    out[way] = dict(
        fast = timm.layers.fast_norm.is_fast_norm(),
        rms = [m.rms_norm2d is compiler.rms_norm2d for m in (timm.layers.fast_norm, timm.layers.norm)],
        # Python 3.13 changed what exec() leaves for eval(), so nothing is compiled there, as before.
        compiled = [hasattr(c.forward, "get_compiler_config") for c in
                    (timm.layers.norm_act.BatchNormAct2d, timm.models._efficientnet_blocks.ConvNormAct)],
        loader = type(timm.__spec__.loader).__name__,
    )
    for name in [n for n in sys.modules if n.split(".")[0] == "timm"]: del sys.modules[name]
    compiler.compile_timm_models(False, {})
    assert "timm" not in sys.modules
print("RESULT " + json.dumps(out))
"""


def test_timm_and_gemma3n_are_patched_at_first_use_only(tmp_path):
    for name, source in FAKE_TIMM.items():
        path = tmp_path / "fake" / name
        path.parent.mkdir(parents = True, exist_ok = True)
        path.write_text(source)
    env = dict(os.environ, UNSLOTH_COMPILE_LOCATION = str(tmp_path / "cache"))
    env.setdefault("UNSLOTH_ALLOW_CPU", "1")
    command = [sys.executable, "-c", SCRIPT, str(ROOT), str(tmp_path / "fake")]
    proc = subprocess.run(command, capture_output = True, text = True, timeout = 900, env = env)
    lines = [line for line in proc.stdout.splitlines() if line.startswith("RESULT ")]
    assert lines, proc.stdout[-2000:] + proc.stderr[-3000:]
    out = json.loads(lines[-1][len("RESULT "):])
    assert out.pop("text") == []
    assert out.pop("gemma3n") == dict(kv = True, per_layer = True, mask = True)
    assert len(out) == 5
    for way, state in out.items():
        assert state["fast"] is False, way
        assert state["rms"] == [True, True], way
        assert state["compiled"] == [sys.version_info < (3, 13)] * 2, way
        assert state["loader"] == "SourceFileLoader", way


def test_a_failing_import_or_patch_leaves_the_module_usable(tmp_path, monkeypatch, caplog):
    from unsloth_zoo.import_hooks import when_imported

    monkeypatch.syspath_prepend(tmp_path)
    module = tmp_path / "unsloth_hooked_module.py"
    module.write_text("raise ImportError('needs a newer torchvision')\n")
    ran = []

    def broken(): raise RuntimeError("renamed upstream")
    def patch(): ran.append(sys.modules["unsloth_hooked_module"].VALUE)

    try:
        assert when_imported("unsloth_hooked_module", broken)
        assert when_imported("unsloth_hooked_module", patch)
        assert when_imported("unsloth_hooked_module", patch)
        with pytest.raises(ImportError, match = "newer torchvision"):
            import unsloth_hooked_module
        module.write_text("VALUE = 1  # a file of another size, so no stale bytecode\n")
        import unsloth_hooked_module
        assert ran == [1]
        assert "renamed upstream" in caplog.text
        assert not when_imported("unsloth_hooked_module", patch)
        assert ran == [1]
    finally:
        sys.modules.pop("unsloth_hooked_module", None)
