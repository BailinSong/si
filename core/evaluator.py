"""固定评测器(地基,不可被进化产物修改)。
API 契约:fitness(g, eval_seed) -> dict(eff, gen, cost, detail);triples(seed, n, avoid) 确定性。
任务:少样本情景记忆 + 泛化。两遍回放协议:
  pass A(无奖励)跑出轨迹并判对错;pass B(同种子同初值)按 A 的对错发放奖励再学,以 B 计分。
ponytail: 两遍回放比在线判对多付一倍仿真;单代超预算时再合并为在线判定。"""
import json
import os
import numpy as np

OBJ, LOC, TIME = 8, 8, 4          # 输入共 20 维
ENC, TST = 30, 40                 # 编码段 / 测试段步数
ROUNDS, N_L, N_G = 20, 5, 5       # 学习轮数 / 学习三元组 / 泛化三元组
WIN_LEN = 20                      # 读出头窗口(测试段第 20..40 步)
CACHE = os.path.join(os.path.dirname(__file__), "..", "archive", "mlp_point.json")


def triples(seed, n, avoid=()):
    rng = np.random.default_rng(seed & 0xFFFFFFFF)
    out, tried = [], set(avoid)
    while len(out) < n:
        t = (int(rng.integers(OBJ)), int(rng.integers(LOC)), int(rng.integers(TIME)))
        if t not in tried:
            tried.add(t)
            out.append(t)
    return out


def build_seq(seq, rounds, seed=0):
    """seq × rounds 轮(编码+测试)→ (x (T,20), tests [(t0, WIN_LEN, loc, round)])。"""
    chunks, tests = [], []
    for r in range(rounds):
        for (o, l, t) in seq:
            seg = np.zeros((ENC, 20))
            seg[:8, o] = 1.0
            seg[:8, OBJ + l] = 1.0
            seg[:8, OBJ + LOC + t] = 1.0
            chunks.append(seg)
            cue = np.zeros((TST, 20))
            cue[:8, o] = 1.0
            chunks.append(cue)
            base = sum(c.shape[0] for c in chunks) - TST + 20
            tests.append((base, WIN_LEN, l, r))
    return np.vstack(chunks), tests


def _win_ok(out, t0, loc):
    return int(out[t0:t0 + WIN_LEN].sum(axis=0).argmax()) == loc


def fitness(g, eval_seed=0):
    from .genome import ghash
    from .brain import Sim

    learn = triples(1000 + eval_seed, N_L)
    simseed = (int(eval_seed) * 7919 + ghash(g)) & 0xFFFFFFFF

    xL, testsL = build_seq(learn, ROUNDS)
    outA, _ = Sim(g, simseed).run(xL, np.zeros(len(xL)))
    rw = np.zeros(len(xL))
    for (t0, ln, l, _r) in testsL:
        if _win_ok(outA, t0, l):
            rw[t0 + ln - 1] = 1.0
    outB, spkB = Sim(g, simseed).run(xL, rw)

    acc = np.array([_win_ok(outB, t0, l) for t0, _ln, l, _r in testsL], dtype=float)
    rounds_acc = acc.reshape(ROUNDS, N_L).mean(axis=1)
    rolling = np.convolve(rounds_acc, np.ones(5) / 5, "valid")
    hit_mask = rolling >= 0.8
    reached = bool(hit_mask.any())
    hit = int(np.argmax(hit_mask)) + 4 if reached else ROUNDS - 1
    last3 = float(rounds_acc[-3:].mean())
    eff = 0.7 * (1.0 - hit / ROUNDS) + 0.3 * last3

    gseq = triples(2000 + eval_seed, N_G, avoid=learn)
    xG, testsG = build_seq(gseq, 1)
    outG, _ = Sim(g, simseed + 1).run(xG, np.zeros(len(xG)))
    gacc = float(np.mean([_win_ok(outG, t0, l) for t0, _ln, l, _r in testsG]))

    cost = float(np.clip(spkB / max(len(xL) * 30, 1), 0.0, 1.0))
    return dict(eff=float(eff), gen=gacc, cost=cost,
                detail=dict(reached=reached, hit=hit, last3=last3,
                            eval_seed=int(eval_seed)))


# ---------- 双重基准之二:同参数量 MLP 对照(算一次缓存)----------

def _mlp_inp(o, t):
    inp = np.zeros(20)
    inp[o] = 1.0
    inp[OBJ + LOC + t] = 1.0
    return inp


def _mlp_predict(inp, W1, b1, W2, b2):
    h = np.tanh(inp @ W1 + b1)
    p = np.exp(h @ W2 + b2)
    return p / p.sum()


def mlp_point():
    if os.path.exists(CACHE):
        with open(CACHE) as f:
            return json.load(f)
    rng = np.random.default_rng(0)
    W1, b1 = rng.normal(0, 0.5, (20, 24)), np.zeros(24)
    W2, b2 = rng.normal(0, 0.5, (24, 8)), np.zeros(8)
    learn = triples(1000, N_L)
    lr, epochs = 0.08, 5
    for _r in range(ROUNDS):
        for _e in range(epochs):
            for (o, l, t) in learn:
                inp = _mlp_inp(o, t)
                h = np.tanh(inp @ W1 + b1)
                p = _mlp_predict(inp, W1, b1, W2, b2)
                tgt = np.zeros(8)
                tgt[l] = 1.0
                W2 -= lr * np.outer(h, p - tgt)
                b2 -= lr * (p - tgt)
                dh = (W2 @ (p - tgt)) * (1 - h * h)
                W1 -= lr * np.outer(inp, dh)
                b1 -= lr * dh.mean(axis=0) * N_L
    acc = float(np.mean([
        int(_mlp_predict(_mlp_inp(o, t), W1, b1, W2, b2).argmax()) == l
        for (o, l, t) in learn]))
    gseq = triples(2000, N_G, avoid=learn)
    gacc = float(np.mean([
        int(_mlp_predict(_mlp_inp(o, t), W1, b1, W2, b2).argmax()) == l
        for (o, l, t) in gseq]))
    point = dict(eff=0.3 * acc, gen=gacc, cost=0.15,
                 detail=dict(mlp=True,
                             note="同参数量 MLP(20-24-24-8≈2120 参数),SGD 在线;cost 用 0.15 固定代理"))
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    with open(CACHE, "w") as f:
        json.dump(point, f)
    return point
