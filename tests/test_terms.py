"""可塑性项注册表回归(L4 可改区;新增项在此追加用例,或依赖下方通用契约)。
契约:
  T-SHAPE   每个 TERMS 项 fn(ctx) 返回与 W 同形 (P,Q) 且有限
  T-LEARN   新增项不得破坏参考基因组的主通路(last3 仍 ≥0.4 @ eval_seed=34)
  T-DETER   同一基因组+种子,两次 fitness 结果完全一致(确定性)
python tests/test_terms.py → 退出 0 + "TERMS OK"。"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.terms import TERMS  # noqa: E402
from core.genome import REFERENCE  # noqa: E402
from core.brain import SIZE, EDGES  # noqa: E402
from core.evaluator import fitness  # noqa: E402


def _ref():
    return {k: np.array(v) for k, v in REFERENCE.items()}


def t_shape():
    P, Q = SIZE[EDGES[0][0]], SIZE[EDGES[0][1]]
    rng = np.random.default_rng(0)
    ctx = dict(ypre=rng.random(P), yq=rng.random(Q), elig=rng.random(P),
               ap=rng.integers(0, 50, (P, Q)), aq=rng.integers(0, 50, (P, Q)),
               w=rng.random((P, Q)), w0=rng.random((P, Q)), n_mod=0.5)
    for term in TERMS:
        dW = term["fn"](ctx)
        assert dW.shape == (P, Q), "term %s shape" % term["name"]
        assert np.all(np.isfinite(dW)), "term %s unbounded" % term["name"]
    print("T-SHAPE ok: %d terms" % len(TERMS))


def t_learn():
    f = fitness(_ref(), 34)
    assert f["detail"]["last3"] >= 0.4, "新增项破坏了主通路 last3=%.2f" % f["detail"]["last3"]
    print("T-LEARN ok: last3=%.2f" % f["detail"]["last3"])


def t_det():
    f1, f2 = fitness(_ref(), 5), fitness(_ref(), 5)
    assert (f1["eff"], f1["gen"], f1["cost"]) == (f2["eff"], f2["gen"], f2["cost"])
    print("T-DETER ok")


ALL = [t_shape, t_learn, t_det]

if __name__ == "__main__":
    for fn in ALL:
        fn()
    print("TERMS OK")

# L4-APPEND-CASES
