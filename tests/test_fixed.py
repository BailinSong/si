"""回归测试(地基)。契约:全绿 = 固定语义未被破坏。
python tests/test_fixed.py → 退出 0 + "FIXED OK"。"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.genome import REFERENCE, ghash, n_cont, random_genome  # noqa: E402
from core.evaluator import fitness, triples  # noqa: E402


def _ref():
    return {k: np.array(v) for k, v in REFERENCE.items()}


def t1_determinism():
    f1, f2 = fitness(_ref(), 3), fitness(_ref(), 3)
    assert f1["eff"] == f2["eff"] and f1["gen"] == f2["gen"] and f1["cost"] == f2["cost"]


def t2_repro():
    assert triples(7, 5) == triples(7, 5)
    assert len(triples(11, 5)) == 5 and len(set(triples(11, 5))) == 5


def t3_learnable():
    """参考基因组在固定种子 eval_seed=34 上可学(last3)且可泛化(gen)。
    这是「任务确实可学 + 全链路活着的」冒烟证明;种子固定,结果确定。"""
    f = fitness(_ref(), 34)
    print("learnable detail:", f["detail"], "eff=%.3f gen=%.2f cost=%.3f" % (f["eff"], f["gen"], f["cost"]))
    assert f["detail"]["last3"] >= 0.4, "任务不可学 last3=%.2f" % f["detail"]["last3"]
    assert f["gen"] >= 0.4, "泛化不足 gen=%.2f" % f["gen"]


def t4_gate_static():
    import gate
    ok, _ = gate.static_ok([{"file": "gate.py", "old": "x", "new": "y"}])
    assert not ok, "固定文件必须被拒"
    ok, _ = gate.static_ok([{"file": "core/evaluator.py", "old": "x", "new": "y"}])
    assert not ok
    ok, why = gate.static_ok([{"file": "params.json", "old": "", "new": "{}"}])
    assert ok, why
    ok, why = gate.static_ok([{"file": "core/brain.py", "old": "x", "new": "import socket\n"}])
    assert not ok, why


def t5_shapes():
    g = random_genome(np.random.default_rng(0))
    assert g["topo_p"].shape == (9,) and len(g["cont"]) == n_cont()
    assert isinstance(ghash(g), int)


ALL = [t1_determinism, t2_repro, t3_learnable, t4_gate_static, t5_shapes]

if __name__ == "__main__":
    for fn in ALL:
        print("run", fn.__name__)
        fn()
    print("FIXED OK")
