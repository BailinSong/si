"""基因组:拓扑 + 超参(定长,前) + 可塑性权重(变长,尾)。L4 可改区。
布局(关键不变量):cont = [eta, tau, theta, plast_0 ... plast_{k-1}]。
定长在前、变长在尾,注册表增长时旧基因组尾补 0 自然对齐,语义不破。"""
import numpy as np
from .terms import TERMS

EDGE_NAMES = ["enc_hip", "enc_cort", "hip_cort", "enc_out", "hip_out", "cort_out",
              "hip_hip", "cort_cort", "out_out"]
EDGES = [
    ("enc", "hip"), ("enc", "cort"), ("hip", "cort"),
    ("enc", "out"), ("hip", "out"), ("cort", "out"),
    ("hip", "hip"), ("cort", "cort"), ("out", "out"),  # 自递归:模式完成/自联想必需
]
N_HYPER = 3  # eta, tau, theta
HYPER_LO = np.array([1e-4, 0.3, 0.4])
HYPER_HI = np.array([0.05, 8.0, 3.0])


def n_plast():
    return len(TERMS)


def n_cont():
    return N_HYPER + len(TERMS)


def clip_cont(c):
    from .terms import norm_alpha
    c = np.asarray(c, float)
    hyper = np.clip(c[:N_HYPER], HYPER_LO, HYPER_HI)
    plast = norm_alpha(c[N_HYPER:])
    return plast, hyper


def cont_scale():
    """每坐标步长缩放:σ 取域宽分数。eta 比 tau 小 ~5 个量级,单一标量 σ 无法兼顾。"""
    return np.concatenate([HYPER_HI - HYPER_LO, np.full(n_plast(), 4.0)])


def sanitize_cont(c):
    """规范全长 cont:hyper 夹到 [LO,HI],plast 补齐并夹到 ±2。"""
    plast, hyper = clip_cont(c)
    return np.concatenate([hyper, plast])


def random_cont(rng):
    return np.concatenate([
        rng.uniform(HYPER_LO, HYPER_HI),
        rng.uniform(-1.0, 1.0, n_plast()),
    ])


def random_genome(rng):
    p = (rng.random(len(EDGES)) < 0.8).astype(np.int8)
    p[0] = 1  # enc_hip 保底
    return dict(topo_p=p, topo_t=rng.integers(0, 3, len(EDGES)),
                cont=random_cont(rng))


def mutate(g, rng, sigma=0.15):
    g = {k: v.copy() for k, v in g.items()}
    if rng.random() < 0.30:
        i = int(rng.integers(len(EDGES)))
        g["topo_p"][i] ^= 1
    if rng.random() < 0.20:
        i = int(rng.integers(len(EDGES)))
        g["topo_t"][i] = int(rng.integers(3))
    n = n_cont()
    old = np.asarray(g["cont"], float)[:n]
    old = np.pad(old, (0, n - len(old))) if len(old) < n else old
    g["cont"] = sanitize_cont(old + cont_scale() * rng.normal(0.0, sigma, n))
    return g


def ghash(g):
    import zlib
    raw = repr((tuple(int(x) for x in g["topo_p"]),
                tuple(int(x) for x in g["topo_t"]),
                tuple(float(x) for x in np.round(np.asarray(g["cont"], float), 4)))).encode()
    return zlib.crc32(raw) & 0xFFFFFFFF


# 手调可学个体:enc→out(兴)+ out→out(抑),hebb 2.5 / l1 0.05 平衡(共发放率恰过临界),
# 稳态不饱和。该个体在 eval_seed=34 上 last3=0.40 且泛化 gen=0.40(见 tests/test_fixed.py t3)。
# cont 布局: [eta, tau, theta, hebb, anti, three, elig, stdp, l1, homeo]
REFERENCE = dict(
    topo_p=np.array([0, 0, 0, 1, 0, 0, 0, 0, 1], dtype=np.int8),
    topo_t=np.array([0, 0, 0, 0, 0, 0, 0, 0, 1], dtype=np.int8),
    cont=np.array([0.01, 2.0, 1.2,
                   2.5, 0.0, 0.5, 0.0, 0.0, 0.05, 0.1]),
)
