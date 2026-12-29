"""MAP-Elites + 格内自适应-λ(CMA-lite)+ 跨格路由。L4 可改区。
ponytail: 采样为坐标缩放版(σ=域宽分数); 跨格路由: 落他格的候选不丢弃,
空格入格/更优替换(多样性机制, 搜索空间不被初始锚点锁死)。
平台期升级序: 路由+坐标缩放 → 全局精英 CMA-ES → 服务器算力。
格数/候选数由 params.json 运行时可调(L4 效率优先旋钮)。"""
import json
import os
import numpy as np

from .genome import random_genome, mutate, REFERENCE, n_cont, ghash, cont_scale, sanitize_cont
from .evaluator import fitness

PARAMS = os.path.join(os.path.dirname(__file__), "..", "params.json")
DEFAULT_PARAMS = dict(cells=[4, 4, 4], candidates=2,
                      sigma0=0.25, sigma_min=0.05, sigma_max=0.45)


def load_params():
    p = dict(DEFAULT_PARAMS)
    if os.path.exists(PARAMS):
        p.update(json.load(open(PARAMS)))
    return p


def quality(f, cw=0.0):
    return f["eff"] + f["gen"] - 0.5 * f["cost"] + cw * max(0.0, f["gen"] - 0.5)


def bucketize(f, cells):
    out = []
    for axis, k in zip((f["eff"], f["gen"], f["cost"]), cells):
        out.append(int(np.clip(int(axis * (k - 1) + 0.5), 0, k - 1)))
    return tuple(out)


class Archive:
    def __init__(self, rng, seed=0):
        p = load_params()
        self.cells = tuple(p["cells"])
        self.cands = p["candidates"]
        self.gen = 0
        self._meta = {}
        self.cw = p.get("curiosity_w", 0.0)

    def _cell(self, b):
        return self._meta.setdefault(b, [None, None, np.zeros(n_cont()),
                                          load_params()["sigma0"], 0.0])

    def spawn(self, rng):
        for i in range(int(np.prod(self.cells))):
            g = random_genome(rng) if i else {k: v.copy() for k, v in REFERENCE.items()}
            f = fitness(g, 0)
            self._insert(g, f)

    def _insert(self, g, f):
        b = bucketize(f, self.cells)
        m = self._cell(b)
        if m[0] is None or quality(f, self.cw) > quality(m[1], self.cw):
            cont = np.asarray(g["cont"], float)[:n_cont()]
            m[0] = {k: v.copy() for k, v in g.items()}
            m[1] = f
            m[2] = np.pad(cont, (0, n_cont() - len(cont))) if len(cont) < n_cont() else cont
            m[3] = load_params()["sigma0"]

    def step(self, rng, eval_seed=None):
        p = load_params()
        self.cw = p.get("curiosity_w", self.cw)
        self.cands = p["candidates"]
        es = self.gen if eval_seed is None else eval_seed
        for b in list(self._meta.keys()):
            m = self._meta[b]
            if m[0] is None:
                continue
            cands = []
            s = sanitize_cont(m[2] + cont_scale() * rng.normal(0.0, m[3], n_cont()))
            c1 = {k: v.copy() for k, v in m[0].items()}
            c1["cont"] = s
            cands.append((c1, s))
            cands.append((mutate(m[0], rng), None))
            for c, cs in cands[:self.cands]:
                fc = fitness(c, es)
                nb = bucketize(fc, self.cells)
                if nb == b:
                    if quality(fc, self.cw) > quality(m[1], self.cw):
                        m[0] = c
                        m[1] = fc
                        m[2] = cs if cs is not None else np.asarray(c["cont"], float)
                        m[3] = max(p["sigma_min"], m[3] * 0.7)
                        m[4] = 0.0
                    else:
                        m[4] += 1
                        if m[4] >= 3:
                            m[3] = min(p["sigma_max"], m[3] * 1.25)
                            m[4] = 0
                else:
                    # MAP-Elites 跨格路由: 好个体落到别的格 → 空格入格/更优替换(重种 σ), 保多样性
                    mt = self._cell(nb)
                    if mt[0] is None or quality(fc, self.cw) > quality(mt[1], self.cw):
                        mt[0] = {k: v.copy() for k, v in c.items()}
                        mt[1] = fc
                        mt[2] = sanitize_cont(np.asarray(c["cont"], float))
                        mt[3] = p["sigma0"]
                        mt[4] = 0
        self.gen += 1

    def frontier(self):
        """NSGA 免费副产品:归档里非支配解(eff, gen, -cost)。"""
        pts = [(f["eff"], f["gen"], -f["cost"]) for _, f, *_ in self._meta.values()]
        keep = []
        for p in pts:
            dom = any(q[0] >= p[0] and q[1] >= p[1] and q[2] >= p[2]
                      and any(qa > pa for qa, pa in zip(q, p)) for q in pts)
            if not dom:
                keep.append(p)
        return keep

    def save(self, path):
        blob = {}
        for b, (g, f, mean, sig, stall) in self._meta.items():
            blob[repr(b)] = dict(
                topo_p=g["topo_p"].tolist(), topo_t=g["topo_t"].tolist(),
                cont=g["cont"].tolist(), fit=f, mean=mean.tolist(),
                sigma=sig, stall=int(stall))
        np.savez(path, data=np.array(blob, dtype=object), gen=self.gen)

    @classmethod
    def load(cls, path, rng, seed=0):
        if not os.path.exists(path):
            return None
        z = np.load(path, allow_pickle=True)
        arch = cls(rng, seed)
        arch.gen = int(z["gen"])
        for key, rec in dict(z["data"].item()).items():
            b = tuple(int(x) for x in eval(key))
            g = dict(topo_p=np.array(rec["topo_p"], dtype=np.int8),
                     topo_t=np.array(rec["topo_t"], dtype=np.int8),
                     cont=np.array(rec["cont"], float))
            mean = np.array(rec["mean"], float)
            mean = (np.pad(mean, (0, n_cont() - len(mean)))
                    if len(mean) < n_cont() else mean[:n_cont()])
            mean = sanitize_cont(mean)
            g["cont"] = sanitize_cont(g["cont"])
            arch._meta[b] = [g, rec["fit"], mean,
                             float(rec["sigma"]), int(rec["stall"])]
        return arch
