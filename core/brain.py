"""SNN 仿真:前向-only 脉冲 + 项注册表可塑性(无 autodiff,纯 numpy)。L4 可改区。
契约:Sim(g, seed).run(x (T,20), rewards (T,)) -> (out_spikes (T,8), total_spikes)
ponytail: 单个体 ~1-2s,64 个体每代 ~1-2min;单代超预算再切 jax/torch venv 批量加速。"""
import numpy as np
from .genome import EDGES, clip_cont
from .terms import TERMS, norm_alpha

SIZE = {"enc": 20, "hip": 16, "cort": 16, "out": 8}
ORDER = ["enc", "hip", "cort", "out"]
DRIVE = 3.0
BIAS = 0.0
# 每层自发驱动 (p, gain):out 层背景清零——只由运动共激活+学习输入发放,Hebb 才选得出胜者
BG = {"enc": (0.10, 0.6), "hip": (0.15, 0.8), "cort": (0.15, 0.8),
      "out": (0.0, 0.0)}
W_CLIP = 2.0
# 运动共激活:编码时位置通道直接驱动 out 层(执行动作),Hebb 才能把 ensemble 绑到 out(l)
OUT_MOTOR = 1.5
ELIG_DECAY = 0.85


class Sim:
    def __init__(self, g, seed):
        plast, hyper = clip_cont(g["cont"])
        self.seed = seed & 0xFFFFFFFF
        self.alpha = norm_alpha(plast)  # 对齐当前注册表
        self.eta, self.tau, self.theta = [float(v) for v in hyper]
        rng = np.random.default_rng(seed & 0xFFFFFFFF)
        self.edges = []
        for i, (pre, post) in enumerate(EDGES):
            if not int(g["topo_p"][i]):
                continue
            sign = -1.0 if int(g["topo_t"][i]) == 1 else 1.0
            W = sign * np.abs(rng.uniform(0.0, 0.03, (SIZE[pre], SIZE[post])))
            self.edges.append((pre, post, int(g["topo_t"][i]), W, W.copy()))
        self.decay = float(np.exp(-1.0 / max(self.tau, 1e-3)))
        self._active = bool(np.any(np.abs(self.alpha) > 1e-9))
        self._meta = {}
        for key in [(e[0], e[1]) for e in self.edges]:
            shape = (SIZE[key[0]], SIZE[key[1]])
            self._meta[key] = dict(elig=np.zeros(SIZE[key[0]]),
                                   ap=np.zeros(shape),
                                   aq=np.zeros(shape))

    def run(self, x, rewards):
        T = x.shape[0]
        u = {n: np.zeros(SIZE[n]) for n in ORDER}
        y = {n: np.zeros(SIZE[n], dtype=np.float32) for n in ORDER}
        out_trains, total_spikes, n_mod = [], 0, 0.0
        rng_bg = np.random.default_rng((self.seed + 0xB0B1) & 0xFFFFFFFF)
        off = 0
        bg = {}
        for n in ORDER:
            p, gain = BG[n]
            bg[n] = (rng_bg.random((T, SIZE[n])) < p) * gain
            off += SIZE[n]
        for t in range(T):
            n_mod = 0.8 * n_mod + rewards[t]
            In = {n: np.zeros(SIZE[n]) for n in ("hip", "cort", "out")}
            for pre, post, typ, w, _w0 in self.edges:
                Ip = y[pre] @ w
                if typ == 2:
                    Ip = Ip * max(n_mod, 0.0)
                In[post] += Ip
            u["enc"] = self.decay * u["enc"] + DRIVE * x[t] + BIAS + bg["enc"][t]
            for n in ("hip", "cort"):
                u[n] = self.decay * u[n] + In[n] + BIAS + bg[n][t]
            u["out"] = (self.decay * u["out"] + In["out"] + BIAS + bg["out"][t]
                        + OUT_MOTOR * x[t, 8:16])
            for n in ORDER:
                y[n] = (u[n] > self.theta).astype(np.float32)
                u[n] -= self.theta * y[n]
            total_spikes += int(y["enc"].sum() + y["hip"].sum() + y["cort"].sum() + y["out"].sum())
            out_trains.append(y["out"].copy())
            scale = self.eta * (1.0 + 2.0 * n_mod)
            for pre, post, _typ, w, w0 in self.edges:
                m = self._meta[(pre, post)]
                ap, aq = m["ap"], m["aq"]
                ctx = dict(ypre=y[pre], yq=y[post], elig=m["elig"],
                           ap=ap, aq=aq, w=w, w0=w0, n_mod=n_mod)
                dW = sum(a * term["fn"](ctx)
                         for a, term in zip(self.alpha, TERMS))
                if self._active:
                    w += scale * dW
                    np.clip(w, -W_CLIP, W_CLIP, out=w)
                m["elig"] = ELIG_DECAY * m["elig"] + y[pre]
                ap += 1
                ap[y[pre] > 0, :] = 0
                aq += 1
                aq[:, y[post] > 0] = 0
        return np.stack(out_trains), total_spikes
