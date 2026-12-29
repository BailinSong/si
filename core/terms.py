"""可塑性项注册表(A-open,L4 可改区)。
契约:每项 = dict(name, fn);fn(ctx) -> dW ndarray,形状 (SIZE[pre], SIZE[post])。
ctx 键:ypre, yq(本步发放), elig(预突触发放迹), ap, aq(距上次发放步数),
       w, w0(当前/初始权重), n_mod(调质电平)。
开放规则:只允许*追加*新项,不得改/删既有项(保旧基因组语义);追加须附 tests/ 回归。
注册表顺序 = 基因组 plast 权重顺序;旧个体权重不足处补 0(norm_alpha)。"""
import numpy as np

W_STDP, A_STDP, B_STDP = 40, 1.0, 0.6


def _hebb(c):
    return np.outer(c["ypre"], c["yq"])


def _anti(c):
    return -np.outer(c["ypre"], c["yq"])


def _three(c):
    return c["n_mod"] * np.outer(c["ypre"], c["yq"])


def _elig(c):
    return c["n_mod"] * np.outer(c["elig"], c["yq"])


def _stdp(c):
    """自创:发放间隔依赖,逐突触掩码(与 W 同形 (P,Q))。
    pre 晚于 post 发放(且都在窗口内)→ 增强;反序 → 抑制。"""
    ap, aq = c["ap"], c["aq"]
    post_in = (aq > 0) & (aq <= W_STDP)
    pre_in = (ap > 0) & (ap <= W_STDP)
    return A_STDP * post_in * ((ap > aq) & pre_in) \
        - B_STDP * pre_in * ((aq > ap) & post_in)


def _l1(c):
    return -np.sign(c["w"])


def _homeo(c):
    return -(c["w"] - c["w0"])


TERMS = [
    dict(name="hebb", fn=_hebb),
    dict(name="anti_hebb", fn=_anti),
    dict(name="three_factor", fn=_three),
    dict(name="elig_trace", fn=_elig),
    dict(name="stdp_interval", fn=_stdp),
    dict(name="l1_budget", fn=_l1),
    dict(name="homeo", fn=_homeo),
]


def norm_alpha(v):
    """任意长度 cont-前段 -> 当前注册表长度,尾部补 0。"""
    a = np.zeros(len(TERMS))
    v = np.asarray(v, dtype=float)
    a[:min(len(a), len(v))] = v[:min(len(a), len(v))]
    return np.clip(a, -2.0, 2.0)


def _err_driven(c):
    return np.outer(c["ypre"], 1.0 - c["yq"])

TERMS.append(dict(name="err_driven", fn=_err_driven))

def _l2_budget(c):
    return -0.1 * c["w"]

TERMS.append(dict(name="l2_budget", fn=_l2_budget))

# L4-APPEND
def _curiosity_probe(c):
    return np.outer(c["ypre"], 1.0 - c["yq"]) * c["w"]

TERMS.append(dict(name="curiosity_probe", fn=_curiosity_probe))


