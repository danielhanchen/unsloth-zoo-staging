import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

base = "459ff981bc6764a6e26fc7e2c2171d9f9e74c3e9"
test = "tests/test_mlx_adapter_interop_metal.py"
root = Path.cwd()
with tempfile.TemporaryDirectory() as tmp:
    tree = Path(tmp) / "base"
    subprocess.run(["git", "fetch", "--depth=1", "https://github.com/unslothai/unsloth-zoo.git", base], check=True)
    subprocess.run(["git", "worktree", "add", "--detach", str(tree), base], check=True)
    shutil.copyfile(root / test, tree / test)
    results = {}
    for name, path in (("base", tree), ("head", root)):
        report = Path(tmp) / (name + ".xml")
        env = dict(os.environ, PYTHONPATH=str(path), UNSLOTH_IS_PRESENT="1")
        cmd = """from pathlib import Path
import importlib.util as u, pytest, sys
where = Path(u.find_spec('unsloth_zoo').origin).resolve()
print('granite arm source:', where, flush=True)
assert where.is_relative_to(Path.cwd())
sys.exit(pytest.main(sys.argv[1:]))"""
        p = subprocess.run([sys.executable, "-c", cmd, "-o", "addopts=", test, "-k", "granite", "-v",
                            "--tb=short", "--junitxml", str(report)], cwd=path, env=env)
        tests = ET.parse(report).findall(".//testcase")
        failed = [t.get("name") for t in tests if t.find("failure") is not None]
        assert all(t.find("error") is None and t.find("skipped") is None for t in tests)
        results[name] = {"failed": failed, "count": len(tests), "rc": p.returncode}
        print(name, results[name], flush=True)
    assert results["base"]["rc"] == 1 and results["head"]["rc"] == 0
    assert results["base"]["count"] == results["head"]["count"] >= 13
    for direction in ("reaches_peft_and_comes_back[lora]", "from_peft_loads[lora]"):
        assert any(direction in n for n in results["base"]["failed"])
    Path(sys.argv[-1]).write_text(json.dumps(results))
