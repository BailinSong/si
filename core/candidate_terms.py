"""开放项注册表的候选库:等待 L4 启用的自创可塑性项。
A-open 规则:候选被 proposer 采纳后,以 patch 形式追加进 core/terms.py 的 TERMS
(旧基因组 alpha 补 0,语义不变),并在 tests/test_terms.py 追加一条回归。
候选本身只写不装——装与验由闸门完成。"""
import numpy as np

CANDIDATES = [
    dict(
        name="err_driven",
        note="预测误差驱动:post 未发放时才许增强,发放后撤(非对称稳态,防饱和)",
        src=(
            "def _err_driven(c):\n"
            "    return np.outer(c[\"ypre\"], 1.0 - c[\"yq\"])\n"
            "\n"
            "TERMS.append(dict(name=\"err_driven\", fn=_err_driven))\n"
        ),
    ),
    dict(
        name="l2_budget",
        note="资源预算 L2 版:按 |W| 比例收缩,大权重先让路",
        src=(
            "def _l2_budget(c):\n"
            "    return -0.1 * c[\"w\"]\n"
            "\n"
            "TERMS.append(dict(name=\"l2_budget\", fn=_l2_budget))\n"
        ),
    ),
    dict(
        name="curiosity_probe",
        note="显著性门控惊奇:已大的连接遇到 post 未发放(惊奇)时放大增强——越在乎的连接越被意外调深(好奇心机制)",
        src=(
            "def _curiosity_probe(c):\n"
            "    return np.outer(c[\"ypre\"], 1.0 - c[\"yq\"]) * c[\"w\"]\n"
            "\n"
            "TERMS.append(dict(name=\"curiosity_probe\", fn=_curiosity_probe))\n"
        ),
    ),
]
