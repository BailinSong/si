"""基因组:拓扑 + 可塑性权重(随项注册表伸缩) + 超参。L4 可改区。"""
import numpy as np
from .terms import TERMS

EDGE_NAMES = ["enc_hip", "enc_cort", "hip_cort", "enc_out", "hip_out", "cort_out",
              "hip_hip", "cort_cort", "out_out"]
EDGES = [
    ("enc", "hip"), ("enc", "cort"), ("hip", "cort"),
    ("enc", "out"), ("hip", "out"), ("cort", "out"),
    ("hip", "hip"), ("cort", "cort"), ("out", "out"),  # 自递归:模式完成/自联想必需
]
N_HYPER = 3  # eta, tau, theta(homeo 强度并入项权重)
HYPER_LO = np.array([1e-4, 0.3, 0.4])
HYPER_HI = np.array([0.05, 8.0, 3.0])


def n_plast():
    return len(TERMS)


def n_cont():
    return n_plast() + N_HYPER


def clip_cont(c):
    from .terms import norm_alpha
    plast = norm_alpha(c[:n_plast()])
    hyper = np.clip(np.asarray(c, float)[n_plast():n_plast() + N_HYPER], HYPER_LO, HYPER_HI)
    return plast, hyper


def random_cont(rng):
    return np.concatenate([
        rng.uniform(-1.0, 1.0, n_plast()),
        rng.uniform(HYPER_LO, HYPER_HI),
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
    g["cont"] = old + rng.normal(0.0, sigma, n)
    return g


def ghash(g):
    import zlib
    raw = repr((tuple(int(x) for x in g["topo_p"]),
                tuple(int(x) for x in g["topo_t"]),
                tuple(float(x) for x in np.round(np.asarray(g["cont"], float), 4)))).encode()
    return zlib.crc32(raw) & 0xFFFFFFFF


# 手调可学个体:enc→out(兴)+ out→out(抑),hebb 2.5 / l1 0.05 平衡(共发放率恰过临界),
# 稳态不饱和。该个体在 eval_seed=34 上 last3=0.40 且泛化 gen=0.40(见 tests/test_fixed.py t3)。
REFERENCE = dict(
    topo_p=np.array([0, 0, 0, 1, 0, 0, 0, 0, 1], dtype=np.int8),
    topo_t=np.array([0, 0, 0, 0, 0, 0, 0, 0, 1], dtype=np.int8),
    cont=np.array([2.5, 0.0, 0.5, 0.0, 0.0, 0.05, 0.1,
                   0.01, 2.0, 1.2]),
)
