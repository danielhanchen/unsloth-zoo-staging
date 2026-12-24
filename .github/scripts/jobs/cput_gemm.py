"""fp32 GEMM rate of the libraries a CPU-only torch can reach, at the shapes of a LoRA step."""
import argparse, json, os, subprocess, sys, time
p = argparse.ArgumentParser(); p.add_argument("--out", required=True); p.add_argument("--tiny", action="store_true"); p.add_argument("--child", default=""); p.add_argument("--sec", type=float, default=1.5)
a = p.parse_args(); a.out = os.path.abspath(a.out); sys.stdout.reconfigure(encoding="utf-8", errors="replace")
SHAPES = [(2048, 2048, 8192), (1024, 2048, 8192), (1024, 8192, 2048), (1024, 2048, 2048), (1024, 1024, 3072), (256, 2048, 8192), (512, 2048, 32064), (4, 2048, 8192)]
def child():
    import torch, numpy as np
    thr = int(a.child); torch.set_num_threads(thr); res = []
    if "CPUT_NP" in os.environ:
        from threadpoolctl import threadpool_info; print("np blas", [(d.get("internal_api"), d.get("version"), d.get("architecture"), d["num_threads"]) for d in threadpool_info()], file=sys.stderr)
    def rate(f):
        f(); best = 1e9; s = time.perf_counter()
        while time.perf_counter() - s < a.sec: t = time.perf_counter(); f(); best = min(best, time.perf_counter() - t)
        return best
    pk = lambda w, m: torch.ops.mkldnn._reorder_linear_weight(w.to_mkldnn() if False else w, m)
    def strassen(x, W, pre=None):   # x (M,K) @ W (K,N), one level, Winograd's 7 products; pre: the 4 weight sums
        m, k, n = x.shape[0] // 2, x.shape[1] // 2, W.shape[1] // 2
        A11, A12, A21, A22 = x[:m, :k], x[:m, k:], x[m:, :k], x[m:, k:]; B11, B12, B21, B22 = W[:k, :n], W[:k, n:], W[k:, :n], W[k:, n:]
        if pre is None:
            T1 = B12 - B11; T2 = B22 - T1; T3 = B22 - B12; T4 = T2 - B21
        else: T1, T2, T3, T4 = pre
        S1 = A21 + A22; S2 = S1 - A11; S3 = A11 - A21; S4 = A12 - S2
        C = torch.empty(2 * m, 2 * n); C11, C12, C21, C22 = C[:m, :n], C[:m, n:], C[m:, :n], C[m:, n:]
        P = torch.mm(A11, B11); torch.add(P, torch.mm(A12, B21), out=C11)
        U2 = P.add_(torch.mm(S2, T2)); torch.mm(S1, T1, out=C12); U3 = torch.mm(S3, T3).add_(U2)
        torch.add(U3, C12, out=C22); C12.add_(U2).add_(torch.mm(S4, B22)); torch.sub(U3, torch.mm(A22, T4), out=C21)
        return C
    with torch.no_grad():
        for M, K, N in SHAPES:
            x, W = torch.randn(M, K), torch.randn(K, N) * 0.02; Wt = W.t().contiguous(); ref = torch.mm(x.double(), W.double()) if M * K * N < 1 << 33 else None
            arms = {"torch.mm": lambda: torch.mm(x, W), "torch.mm W.T": lambda: torch.mm(x, Wt.t())}
            try:
                wp = pk(Wt, M); arms["oneDNN packed"] = lambda: torch.ops.mkldnn._linear_pointwise(x, wp, None, "none", [], "")
            except Exception as e: res.append(dict(what="oneDNN packed", err=repr(e)[:200]))
            try: arms["linear_pointwise"] = lambda: torch.ops.mkldnn._linear_pointwise(x, Wt, None, "none", [], "")
            except Exception as e: res.append(dict(what="linear_pointwise", err=repr(e)[:200]))
            try:
                mw = torch.ops.mkl._mkl_reorder_linear_weight(Wt, M)
                arms["MKL packed"] = lambda: torch.ops.mkl._mkl_linear(x, mw, Wt, None, M)
            except Exception as e: res.append(dict(what="MKL packed", err=repr(e)[:200]))
            try:
                torch.backends.quantized.engine = "fbgemm"; f16 = torch.ops.quantized.linear_prepack_fp16(Wt, None); arms["fbgemm fp16 packed"] = lambda: torch.ops.quantized.linear_dynamic_fp16(x, f16)
            except Exception as e: res.append(dict(what="fbgemm fp16 packed", err=repr(e)[:200]))
            xn, wn = x.numpy(), W.numpy()
            if "CPUT_NP" in os.environ: arms = {"numpy OpenBLAS": lambda: xn @ wn}
            elif M >= 256:
                k, n = K // 2, N // 2; B11, B12, B21, B22 = W[:k, :n], W[:k, n:], W[k:, :n], W[k:, n:]; T1 = B12 - B11; T2 = B22 - T1; pre = (T1, T2, B22 - B12, T2 - B21)
                arms["strassen"] = lambda: strassen(x, W); arms["strassen, weight sums kept"] = lambda: strassen(x, W, pre)
            for n_, f in arms.items():
                try:
                    y = torch.as_tensor(f()); s = rate(f); res.append(dict(what=n_, thr=thr, M=M, K=K, N=N, ms=round(s * 1e3, 2), gflops=round(2 * M * K * N / s / 1e9, 1), err=float((y.double() - ref).norm() / ref.norm()) if ref is not None else None))
                except Exception as e: res.append(dict(what=n_, M=M, K=K, N=N, err=repr(e)[:200]))
    json.dump(res, open(a.out, "w"))
if a.child: child(); sys.exit()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cput_bench import cpu_info
R = {"job": "cput_gemm", "passed": True, "cpu": cpu_info(), "runs": {}}; print("CPU", json.dumps(R["cpu"]), flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "threadpoolctl", "psutil"])
log = os.cpu_count(); phys = max(1, log // 2) if not os.environ.get("CPUT_PHYS") else int(os.environ["CPUT_PHYS"])
for name, thr, env in [("mkl", phys, {}), ("mkl all threads", log, {}), ("numpy", phys, {"CPUT_NP": "1"}), ("mkl cbwr avx2", phys, {"MKL_CBWR": "AVX2"}), ("mkl again", phys, {})]:
    o = os.path.abspath("gemm_tmp.json"); r = subprocess.run([sys.executable, os.path.abspath(__file__), "--child", str(thr), "--out", o, "--sec", str(a.sec)], env={**os.environ, "OPENBLAS_NUM_THREADS": str(thr), "OMP_NUM_THREADS": str(thr), **env}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    if r.returncode: print(name, "FAILED", r.returncode, r.stdout[-800:], flush=True); continue
    d = R["runs"][name] = json.load(open(o)); print("==", name, thr, [l for l in r.stdout.splitlines() if "np blas" in l][:1])
    for m in d: print("  ", json.dumps(m), flush=True)
    json.dump(R, open(a.out, "w"))
json.dump(R, open(a.out, "w"))
