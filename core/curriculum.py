"""主动课表(循环层策略):评测器的打分规则是冻结地基,这里只挑「用哪份卷」,不碰评分。
固定考卷池 POOL;弱点图 q[s] 由 refresh() 在 L4 tick 后体检更新,pick() 优先考最弱卷,
全未知时轮询探测。每步追加一行 log/curriculum.jsonl。"""
import json
import os

from .evaluator import fitness
from .mapelites import quality

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG = os.path.join(ROOT, "log", "curriculum.jsonl")


class ActiveCurriculum:
    POOL = [7, 13, 29, 41, 53, 67, 89, 113]

    def __init__(self):
        self.q = {s: None for s in self.POOL}
        self.probes = 0
        self._picks = 0

    def _append(self, row):
        os.makedirs(os.path.dirname(LOG), exist_ok=True)
        with open(LOG, "a") as f:
            f.write(json.dumps(row) + "\n")

    def pick(self, gen, cw=0.0):
        known = [(s, self.q[s]) for s in self.POOL if self.q[s] is not None]
        if known:
            es, wq = min(known, key=lambda kv: kv[1])
            reason = "weak"
        else:
            es = self.POOL[self._picks % len(self.POOL)]
            wq, reason = None, "probe"
        self._picks += 1
        self._append({"gen": gen, "es": es, "reason": reason, "weakest_q": wq})
        return es

    def refresh(self, g_best, cw=0.0):
        pool_q = {}
        for s in self.POOL:
            f = fitness(g_best, s)
            self.q[s] = quality(f, cw)
            pool_q[str(s)] = round(quality(f, cw), 4)
        self.probes += 1
        self._append({"gen": None, "probe": self.probes, "pool_q": pool_q})
        return pool_q
