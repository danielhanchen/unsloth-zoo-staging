# SPDX-License-Identifier: AGPL-3.0-or-later
import argparse
import json
import platform
import sys
import types
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch, Mock

import mlx.core as mx

pkg = sys.modules["unsloth_zoo"] = types.ModuleType("unsloth_zoo")
pkg.__path__ = [str(Path("unsloth_zoo").resolve())]
from unsloth_zoo.mlx import inference as I, speculative as S

assert Path(I.__file__).resolve() == Path("unsloth_zoo/mlx/inference.py").resolve()
assert Path(S.__file__).resolve() == Path("unsloth_zoo/mlx/speculative.py").resolve()
mx.set_default_device(mx.cpu)
parser = argparse.ArgumentParser()
parser.add_argument("--out", required=True)
parser.add_argument("--base", action="store_true")
args = parser.parse_args()
print(platform.platform(), platform.machine(), mx.__version__, mx.default_device(), I.__file__)
if sys.platform == "darwin":
    assert platform.machine() == "arm64"


def nested(code, name):
    matches = [c for c in code.co_consts if isinstance(c, types.CodeType) and c.co_name == name]
    if name == "<lambda>":
        matches = [c for c in matches if c.co_varnames[:5] == ("_", "h", "a", "ids", "values")]
    func, = matches
    print(func.co_filename, func.co_firstlineno, name)
    return func


def test_code(file, name, before, after, use_base):
    path = Path(f"tests/test_mlx_{file}_metal.py")
    text = path.read_text(encoding="utf8")
    assert text.count(before if args.base else after) == 1
    if use_base and not args.base:
        text = text.replace(after, before)
    return nested(compile(text, str(path), "exec"), name)


def projection(base):
    code = test_code("generate", "test_repacked_vocabulary_restores_the_shared_projection_once",
                     "ids, values, *rest: (ids, values)", "ids, values, *rest, **options: (ids, values)", base)
    standin = types.FunctionType(nested(code, "<lambda>"), {})
    class Model:
        _unsloth_vocabulary_native = True
        config = NS(mask_token_id=0)
        def _hidden(self, tokens, hidden, cache):
            return mx.concatenate([hidden[:, :1], hidden], axis=1)
        def _logits(self, x):
            return x * 2
    draft = NS(model=Model(), selector=NS(top_k=2), window_context=None,
               head_shape=lambda *a: None, _eligible=lambda *a: True)
    x = mx.array([[[2., 4., 1.], [3., 0., 7.]]])
    for attention in [False, True]:
        with patch.object(I, "draft_tree", autospec=True, side_effect=standin) as spy:
            try:
                ids, values = I._SparseDrafter.tree(draft, 1, x, [], 3, 3, attention_only=attention)
            except TypeError as exc:
                assert base and "unexpected keyword argument 'attention_only'" in str(exc), exc
                print("BASE:", exc)
            else:
                assert not base
                assert mx.sort(ids, axis=-1).tolist() == [[[0, 1], [0, 2]]]
                assert mx.array_equal(values, mx.take_along_axis(x * 2, ids, axis=-1)).item()
            assert spy.call_count == 1 and spy.call_args.kwargs == {"attention_only": attention}
    print("projection", "base" if base else "head", "both keyword values checked")


def scheduling(base):
    code = test_code("speculative", "test_qwen4_tree_rounds_keep_the_reply_and_each_committed_paths_history",
                     "and (submitted.keys() >= set(map(id, found))) != inference._verify_nax_gpu()",
                     "and submitted.keys() >= set(map(id, found))", base)
    checked = nested(code, "checked")
    for nax in [False, True]:
        for mode in ["all", "drop-one", "exact", "wrong-count"]:
            held, submitted = [], {}
            found = [mx.arange(3) + i for i in range(1 if mode == "wrong-count" else 2)]
            class Ple(dict):
                state = []
            cache = [NS(_unsloth_tree_index=found, offset=2, index_keys=mx.zeros((1,2)),
                        index_position_ids=mx.array([[0,1]]), state=found), Ple({3: mx.array([[5,6]])})]
            def commit(tx, c, path):
                assert path == [0, 1]
            scope = dict(held=held, submitted=submitted, qsa=[0], ple=1, sequence=[5,6],
                         inference=I, commit=commit)
            closure = tuple(types.CellType(scope[k]) for k in checked.co_freevars)
            hook = types.FunctionType(checked, {}, closure=closure)
            submit = mx.async_eval
            def record(*a):
                if len(a) == 1 and isinstance(a[0], list) and a[0][0] is found[0]:
                    if mode == "drop-one":
                        a = (a[0][:-1],)
                    submitted.update((id(x), x) for x in a[0])
                return submit(*a)
            tree = NS(tokens=mx.array([5,6]), rank=mx.arange(2), block=None)
            row = NS(draft=NS(), pending=5, draft_n=0, draft_n_accepted=0, finished=False,
                     take=lambda tokens, scores: tokens)
            drafter = NS(tree=lambda *a: tree, tree_budget=None, tree_calibration=None,
                         predraft=Mock(), prefetch=Mock(), push=Mock(), trained_depth=1)
            ctrl = S.DraftController.__new__(S.DraftController)
            ctrl.record_round = Mock()
            engine = NS(_rows=[row], drafter=drafter, _stream=mx.default_stream(mx.cpu),
                        _verify_tree=lambda *a: (mx.zeros((1,2,8)),mx.zeros((1,2,4)),None),
                        _greedy_tree_target=lambda *a: mx.array([6,7]), _cache=cache, controller=ctrl,
                        _exact=mode == "exact", _invariant=True, draft_cache=[], _materialize_deferred=Mock())
            with (patch.object(I, "_verify_nax_gpu", return_value=nax), patch.object(mx, "async_eval", record),
                  patch.object(I, "draft_tree_accept", return_value=(mx.arange(2), mx.array([1,1]))),
                  patch.object(I, "tree_commit", hook)):
                result = S.SpeculativeEngine._tree_round(engine, S.RoundPlan("round", tree=2), [NS(remaining=None)])
            assert result == [[6,7]]
            assert len(submitted) == {"all":2, "drop-one":1, "wrong-count":1, "exact":0}[mode]
            expected = (mode == "all") if not base or not nax else mode in ("drop-one", "exact")
            print("base" if base else "head", "nax flag", nax, mode, "held", held)
            assert held == [expected, True]


for base in ([True] if args.base else [True, False]):
    projection(base)
    scheduling(base)
report = dict(job="mac_tree4322", passed=True, checks={"tree_contract": {"ok":True}}, device=str(mx.default_device()))
Path(args.out).write_text(json.dumps(report))
print("JOB_RESULT", json.dumps(report))
