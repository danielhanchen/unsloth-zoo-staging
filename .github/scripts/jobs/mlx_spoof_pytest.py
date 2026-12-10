"""Run MLX Metal pytest selections with the Apple GPU class spoofed, per arm (head = this checkout, base = a SHA).

The GitHub macOS runner's paravirtual GPU reports no `applegpu_gNN` architecture, so every unsloth_zoo Metal route
gated on the GPU class (Qwen4 stream HC read, Fast Verify reads) stays off and its tests skip. This job reports an
architecture so those kernels compile and run on the runner's real Metal device, then checks their tests ran
(not skipped). Correctness only: no timing, and a class with tensor units (g17+) must not be spoofed on an M1.
Exit 0 all arms pass with >= --min-ran tests run each, 1 otherwise.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

PLUGIN = '''
import os, pytest
ARCH = os.environ["SPOOF_GPU_ARCH"]
ROOT = os.path.realpath(os.environ["SPOOF_ARM_ROOT"])

def pytest_configure(config):
    import mlx.core as mx
    import unsloth_zoo
    real = mx.device_info().get("architecture")
    origin = os.path.realpath(unsloth_zoo.__file__)
    print(f"[spoof] real architecture={real!r} spoofed={ARCH!r} unsloth_zoo={origin}", flush=True)
    if not origin.startswith(ROOT + os.sep):
        raise pytest.UsageError(f"arm imports {origin}, not its own tree {ROOT}")
    if not ARCH:
        return
    from unsloth_zoo.mlx import nax
    nax._gpu_architecture = lambda: ARCH
    for name in dir(nax):
        fn = getattr(nax, name)
        if hasattr(fn, "cache_clear"):
            fn.cache_clear()
    print(f"[spoof] gpu_generation={nax._gpu_generation()} nax_gpu={nax._nax_gpu()}", flush=True)
'''


def run_arm(label, root, selections, arch, junit_dir):
    env = dict(os.environ, SPOOF_GPU_ARCH = arch, SPOOF_ARM_ROOT = root, PYTHONPATH = root + os.pathsep + junit_dir)
    totals = {"passed": 0, "failed": 0, "skipped": 0, "errors": 0}
    runs = []
    for i, selection in enumerate(selections):
        path, _, expr = selection.partition("::")
        junit = os.path.join(junit_dir, f"{label}_{i}.xml")
        cmd = [sys.executable, "-m", "pytest", "-p", "spoof_plugin", "-q", "-rs", "-o", "addopts=",
               f"--junitxml={junit}", *path.split()] + (["-k", expr] if expr else [])
        start = time.time()
        rc = subprocess.call(cmd, cwd = root, env = env)
        counts = {"passed": 0, "failed": 0, "skipped": 0, "errors": 0}
        if os.path.exists(junit):
            import xml.etree.ElementTree as ET
            for case in ET.parse(junit).getroot().iter("testcase"):
                tags = {child.tag for child in case}
                key = ("failed" if "failure" in tags else "errors" if "error" in tags
                       else "skipped" if "skipped" in tags else "passed")
                counts[key] += 1
        for k in totals:
            totals[k] += counts[k]
        runs.append({"selection": selection, "rc": rc, "seconds": round(time.time() - start, 1), **counts})
        print(f"[{label}] {selection}: rc={rc} {counts}", flush = True)
    return {"root": root, "runs": runs, **totals}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default = "applegpu_g13s", help = "'' = no spoof")
    ap.add_argument("--select", action = "append", required = True, help = "PATH[::-k EXPR], repeatable")
    ap.add_argument("--base-select", action = "append", help = "selections for the base arm (default --select)")
    ap.add_argument("--base-sha", help = "also run the base arm at this commit")
    ap.add_argument("--min-ran", type = int, default = 1, help = "min passed+failed per arm")
    ap.add_argument("--out", required = True)
    args = ap.parse_args()

    work = tempfile.mkdtemp(prefix = "spoof_")
    with open(os.path.join(work, "spoof_plugin.py"), "w", encoding = "utf-8") as f:
        f.write(PLUGIN)
    arms = {"head": run_arm("head", os.getcwd(), args.select, args.arch, work)}
    if args.base_sha:
        base = os.path.join(work, "base")
        subprocess.check_call(["git", "fetch", "--depth", "1", "origin", args.base_sha])
        subprocess.check_call(["git", "worktree", "add", "--detach", base, args.base_sha])
        arms["base"] = run_arm("base", base, args.base_select or args.select, args.arch, work)
    checks = {}
    for label, arm in arms.items():
        ran = arm["passed"] + arm["failed"]
        checks[f"{label}_ran"] = {"ok": ran >= args.min_ran, "detail": f"{ran} ran, {arm['skipped']} skipped"}
        checks[f"{label}_green"] = {"ok": arm["failed"] == 0 and arm["errors"] == 0
                                    and all(r["rc"] in (0, 5) for r in arm["runs"]),
                                    "detail": f"{arm['failed']} failed, {arm['errors']} errors"}
    passed = all(c["ok"] for c in checks.values())
    result = {"job": "mlx_spoof_pytest", "arch": args.arch, "arms": arms, "checks": checks, "passed": passed,
              "finished": True}
    with open(args.out, "w", encoding = "utf-8") as f:
        json.dump(result, f, indent = 2)
    print("JOB_RESULT " + json.dumps({"passed": passed, "checks": checks}))
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
