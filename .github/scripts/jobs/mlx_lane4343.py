# SPDX-License-Identifier: AGPL-3.0-only
import ast
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

source = Path("unsloth_zoo/mlx/inference.py").read_text(encoding="utf-8")
down = source.split('name = "unsloth_verify_moe_down_combine"', 1)[1]
code = down.split("I, lane, value);", 2)[2].split("}", 1)[1].split("threadgroup_barrier", 1)[0].strip()
old = """if (lane == 0) {
                for (int r = 0; r < DR; ++r) products[slot * DR + r] = common ? T(value[r]) : T(value[r]) * scores[slot];
            }"""
assert "result[i] = simd_sum(result[i]);" in source.split("struct Dots {")[1].split("METAL_FUNC void gate_up_rows")[0]
tiles = [ast.literal_eval(line.split("=", 1)[1].strip())[-1] for line in source.splitlines()
         if line.startswith(("_PLAIN_MOE_DECODE_TILES =", "_PLAIN_MOE_VERIFY_TILES ="))]
assert tiles == [1, 8], tiles
cpp = r"""
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <random>
using uint = unsigned;
using T = float;
float select(float a, float b, bool c) {return c ? b : a;}
int writes, bad, serial;
uint active;
struct Cell {
  int row;
  float expected;
  int n;
  void operator=(float v) {
    if (++n != 1 || std::memcmp(&expected,&v,4)) ++bad;
    if (active != uint(row)) ++serial;
    ++writes;
  }
};
template<int DR> void check() {
  std::mt19937 gen(42);
  for (int TOP=1;TOP<32;++TOP) for(int rep=0;rep<64;rep++) {
    Cell products[32*DR]{};
    float scores[31];
    for (int slot=0;slot<=TOP;++slot) {
      bool common=slot==TOP;
      if(!common) scores[slot]=std::ldexp(float(gen() % 65536),-16);
      float value[DR];
      for(int r=0;r<DR;r++) {
        uint u=gen();
        const uint edge[]={0,0x80000000u,0x7f800000u,0xff800000u,1,0x7fc00001u};
        if (rep<6) u=edge[rep];
        std::memcpy(&value[r],&u,4);
        products[slot*DR+r]={r,common?value[r]:value[r]*scores[slot],0};
      }
      for (uint lane=0;lane<32;++lane) {
        active=lane;
        EPILOGUE
      }
    }
    for(int i=0;i<(TOP+1)*DR;++i) if (products[i].n!=1) ++bad;
  }
}
int main() {
  check<1>(); check<8>();
  std::printf("stores=%d wrong_or_missing=%d non_owner_stores=%d\n",writes,bad,serial);
  return bad ? 2 : serial ? 1 : 0;
}
"""
def host():
    with tempfile.TemporaryDirectory(dir=".") as tmp:
        path = Path(tmp) / "check"
        for name, body, expected in [("reverted", old, 1), ("candidate", code, 0),
                                      ("wrong_lane", code.replace("lane == uint(r)", "lane == uint(r+1)"), 2)]:
            subprocess.run(["c++", "-std=c++17", "-x", "c++", "-", "-o", str(path)], text=True,
                           input=cpp.replace("EPILOGUE", body), check=True)
            print(name, flush=True)
            assert subprocess.run([str(path)]).returncode == expected

def metal():
    import mlx.core as mx
    print("MLX", mx.__version__, mx.default_device(), platform.machine(), flush=True)
    assert platform.machine() == "arm64"
    if not mx.metal.is_available():
        print("NO METAL, host replay only")
        return False
    prefix = """
        uint lane = thread_index_in_simdgroup;
        uint slot = simdgroup_index_in_threadgroup;
        bool common = slot == TOP;
        threadgroup T products[(TOP+1)*DR];
        float value[DR];
        for(int r=0; r<DR; ++r) value[r]=simd_sum(x[(slot*DR+r)*32+lane]);
    """
    suffix = """
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < DR) y[slot*DR+lane]=products[slot*DR+lane];
    """
    kernels = [mx.fast.metal_kernel(name="lane_check_"+name, input_names=["x","scores"],
                 output_names=["y"], source=prefix+body+suffix, compile_options={"math_mode":"safe"})
               for name,body in [("base",old),("head",code)]]
    mx.random.seed(42)
    for dr in tiles:
        for top in (1, 8, 10, 31):
            size = (top+1)*dr
            data = [mx.random.normal((size*32,)), mx.random.uniform(shape=(top,)).astype(mx.bfloat16)]
            a,b = [k(inputs=data, template=[("T",mx.bfloat16),("DR",dr),("TOP",top)],
                     grid=(32,top+1,1), threadgroup=(32,top+1,1),
                     output_shapes=[(size,)],output_dtypes=[mx.bfloat16])[0] for k in kernels]
            assert mx.array_equal(a.view(mx.uint16),b.view(mx.uint16)).item()
            print("Metal exact", dr, top, flush=True)
    subprocess.run([sys.executable,"-m","pytest","-v","-rs","tests/test_mlx_moe_metal.py",
                    "-k","plain_moe_qwen4_matches_stock_without_gather_graph or plain_moe_qwen4_failed_actual_verdict_stays_native"],check=True)
    return True

host()
if platform.system()=="Darwin":
    result = dict(job="mlx_lane4343", passed=True, summary=dict(host=True,metal=metal()))
    print("JOB_RESULT", json.dumps(result))
    Path(sys.argv[sys.argv.index("--out")+1]).write_text(json.dumps(result))
