# SPDX-License-Identifier: AGPL-3.0-or-later
import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

parser = argparse.ArgumentParser()
parser.add_argument("--out", type=Path)
args = parser.parse_args()
sha = "6b596950f834c77560c98512e17d4e76a19cb87c"
test = Path("tests/test_mlx_gguf_moe_export_metal.py")
print(platform.platform(), platform.machine(), flush=True)
result = {}
with tempfile.TemporaryDirectory(dir=Path.cwd()) as td:
    path = Path(td)
    if subprocess.call(["git", "cat-file", "-e", sha], stderr=subprocess.DEVNULL):
        subprocess.run(["git", "fetch", "--depth=1", "https://github.com/unslothai/unsloth-zoo.git", sha], check=True)
    base = path / "base"
    subprocess.run(["git", "worktree", "add", "--detach", str(base), sha], check=True)
    shutil.copyfile(test, base / test)
    for arm, root in (("base", base), ("head", Path.cwd())):
        xml = path / (arm + ".xml")
        env = dict(os.environ, PYTHONPATH=str(root) + os.pathsep + os.getenv("PYTHONPATH", ""))
        probe = """from pathlib import Path
import mlx.core as mx
from unsloth_zoo.mlx import utils
print(utils.__file__, mx.default_device(), flush=True)
assert Path(utils.__file__).resolve() == Path('unsloth_zoo/mlx/utils.py').resolve()
"""
        subprocess.run([sys.executable, "-c", probe], cwd=root, env=env, check=True)
        r = subprocess.run([sys.executable, "-m", "pytest", str(test), "-v", "--tb=short",
                            "-k", "hybrid_models or lfm2_vl", f"--junitxml={xml}"], cwd=root, env=env)
        cases = list(ET.parse(xml).iter("testcase"))
        result[arm] = {t.get("name"): [c.get("message") for c in t if c.tag in ("failure", "error", "skipped")] for t in cases}
        print(arm, result[arm], flush=True)
        assert len(cases) == 5
        if arm == "base":
            assert r.returncode == 1 and all(t.find("failure") is not None for t in cases)
            assert all("assert " in t.find("failure").get("message") for t in cases)
        else:
            assert r.returncode == 0 and not any(result[arm].values())
    assert result["base"].keys() == result["head"].keys()
    subprocess.run(["git", "restore", str(test)], cwd=base, check=True)
    subprocess.run(["git", "worktree", "remove", str(base)], check=True)
args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
