"""语言层 v0——让存档最优个体「提问」;一个问题=一条可检验的预测;
提问策略=最不确定优先(好奇采样);世界=冻结确定性数据,不是考卷。
成本:每次 predict ~70 步 Sim(约 0.3s),8 问 ≈ 3s;面板按需调用,不进进化循环。
ponytail: 提问固定取存档里同一个体的读出头,世界=8 条冻结三元组,
个体变强后问题应升级为「预测它没学过的组合」(换 world 种子/负样本)。"""
import json
import os
import time

import numpy as np
from .brain import Sim
from .evaluator import build_seq, triples

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG = os.path.join(ROOT, "log", "dialogue.jsonl")


def world():
    """8 条「世界事实」= 冻结评测器的确定性三元组(纯数据,评测器本身没被改动)。"""
    return triples(999, 8)


def predict(g, olt, seed=0):
    """给定三元组 (o,l,t):把 (o,t) 线索喂进个体,读出 8 位置分布。
    返回 (p, ent):p=(8,) 位置概率;ent=归一化熵 ∈[0,1](1=最不确定)。"""
    x, tests = build_seq([olt], 1)
    out, _ = Sim(g, seed).run(x, np.zeros(len(x)))
    t0, L, _loc, _r = tests[0]
    p = out[t0:t0 + L].mean(axis=0)
    p = np.clip(p, 1e-6, None)
    p = p / p.sum()
    ent = float(-(p * np.log(p)).sum() / np.log(8))
    return p, ent


def dialogue(g, n_q=8, seed=0):
    """让 g「提问」n_q 条世界事实:逐条 predict,按不确定度降序先问最没把握的。
    返回面板 dict(qs 只回面板);另向 log/dialogue.jsonl 追加一行摘要(不写 qs)。"""
    facts, seen = [], set()
    for (o, l, t) in world():
        if (o, t) in seen:
            continue
        seen.add((o, t))
        facts.append((o, l, t))
        if len(facts) == n_q:
            break
    qs = []
    for (o, l, t) in facts:
        p, ent = predict(g, (o, l, t), seed)
        pred = int(p.argmax())
        qs.append(dict(o=o, t=t, pred=pred, true=l, hit=(pred == l),
                      conf=round(float(p.max()), 3), ent=round(ent, 3)))
    qs.sort(key=lambda q: -q["ent"])
    acc = round(sum(q["hit"] for q in qs) / len(qs), 3) if qs else 0.0
    with open(LOG, "a") as f:
        f.write(json.dumps(dict(ts=time.time(), seed=seed, acc=acc,
                                asked_unfirst=qs[0]["ent"] if qs else None)) + "\n")
    return dict(seed=seed, n=n_q, acc=acc, qs=qs)


def request_knowledge(g, hint, n_q=5, L=6, seed=0):
    """si 主动: 就自己最弱处(hint)向教练索取新课 → LLM 造世界(facts) → 同评测器两遍回放
    (pass A 无奖励 / pass B 按 A 对错放奖励再学)→ 学前/学后对照。世界是 LLM 新造的,不在任何考卷里;
    本通道只写 log/knowledge.jsonl, 不碰进化分(评测器仍是唯一记分员)。"""
    from . import coach
    from .evaluator import WIN_LEN
    w = coach.llm_world(n_q, hint)
    facts = [tuple(f) for f in w["facts"]]
    xL, testsL = build_seq(facts, L)
    outA, _ = Sim(g, seed).run(xL, np.zeros(len(xL)))
    rw = np.zeros(len(xL))
    for (t0, ln, l, _r) in testsL:
        if int(outA[t0:t0 + WIN_LEN].sum(axis=0).argmax()) == l:
            rw[t0 + ln - 1] = 1.0
    outB, _ = Sim(g, seed).run(xL, rw)

    def accs(out):
        a = np.array([int(out[t0:t0 + WIN_LEN].sum(axis=0).argmax()) == l
                      for t0, _ln, l, _r in testsL], dtype=float)
        return a.reshape(L, n_q).mean(axis=1)  # 每轮正确率

    pre, post = accs(outA), accs(outB)
    row = dict(ts=time.time(), hint=str(hint)[:120], rule=w["rule"], n=n_q,
               pre=round(float(pre.mean()), 3), post=round(float(post.mean()), 3),
               up=round(float(post.mean() - pre.mean()), 3))
    fp = os.path.join(ROOT, "log", "knowledge.jsonl")
    os.makedirs(os.path.dirname(fp), exist_ok=True)
    with open(fp, "a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return row


def dialogue_llm(g, n_q=8, seed=0):
    """同 dialogue(),但世界 = coach.llm_world(n_q) 的 facts(LLM 造的世界,每题 true 取该事实的 l)。
    返回 dict 多 "rule"(世界规则);log 行加 "world":"llm"(冻结世界的行保持原样)。"""
    from . import coach
    w = coach.llm_world(n_q)
    seen = set()
    qs = []
    for (o, l, t) in w["facts"]:
        if (o, t) in seen:
            continue
        seen.add((o, t))
        p, ent = predict(g, (o, l, t), seed)
        pred = int(p.argmax())
        qs.append(dict(o=o, t=t, pred=pred, true=l, hit=(pred == l),
                       conf=round(float(p.max()), 3), ent=round(ent, 3)))
    qs.sort(key=lambda q: -q["ent"])
    acc = round(sum(q["hit"] for q in qs) / len(qs), 3) if qs else 0.0
    with open(LOG, "a") as f:
        f.write(json.dumps(dict(ts=time.time(), seed=seed, acc=acc,
                                asked_unfirst=qs[0]["ent"] if qs else None,
                                world="llm")) + "\n")
    return dict(seed=seed, n=n_q, acc=acc, qs=qs, rule=w["rule"], world="llm")
