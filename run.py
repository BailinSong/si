"""daemon:无上限代循环 + 断点 + 看门狗(单代 2h 超时或崩溃 → HALT.md 并停)。
ponytail: 外部拉起/自愈(如 launchd)留到需要长挂时再加;现在靠人工或 nohup。
用法:python run.py   环境变量 SI_GENS=N 可限代数(调试用)。"""
import json
import os
import signal
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
CKPT = os.path.join(ROOT, "ckpt", "last.npz")
LOG = os.path.join(ROOT, "log", "gen.jsonl")
WATCHDOG_S = 7200


class _Halt(Exception):
    pass


def l4_tick(arch):
    """每 5 代:系统提出一个自改补丁,交固定闸门;全绿自动合入,失败自动回滚。"""
    from core import proposer
    patch = proposer.propose(arch)
    if not patch:
        return "none"
    path = os.path.join(ROOT, "log", "l4_patch_%04d.json" % arch.gen)
    with open(path, "w") as f:
        json.dump(patch, f, ensure_ascii=False)
    import gate
    rc = gate.run(path)
    if rc != 0 and patch.get("cand_name"):
        proposer.mark_rejected(patch["cand_name"])  # 被拒候选记墓碑, 下个 tick 跳过, 不再原地打转
    print("L4 gen%d: %s -> %s" % (arch.gen, patch["desc"][:50], "MERGED" if rc == 0 else "rc=%s" % rc))
    return rc


def _alarm(sig, frame):
    with open(os.path.join(ROOT, "HALT.md"), "w") as f:
        f.write("看门狗:单代超 %ds,挂起 @ %s\n" % (WATCHDOG_S, time.ctime()))
    raise _Halt()


def main():
    from core.mapelites import Archive, quality, load_params
    from core.curriculum import ActiveCurriculum
    rng = np.random.default_rng(int(time.time()) & 0x7FFFFFFF)
    arch = Archive.load(CKPT, rng)
    if arch is None:
        arch = Archive(rng)
        arch.spawn(rng)
        print("spawned gen0: %d cells" % len(arch._meta))
    cur = ActiveCurriculum()
    os.makedirs(os.path.dirname(CKPT), exist_ok=True)
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    while True:
        signal.signal(signal.SIGALRM, _alarm)
        signal.alarm(WATCHDOG_S)
        t0 = time.time()
        cw = load_params().get("curiosity_w", 0.0)
        es = cur.pick(arch.gen)
        try:
            arch.step(rng, eval_seed=es)
        except _Halt:
            print("WATCHDOG: 单代超时,挂起(断点已存,可重启续跑)")
            return 1
        finally:
            signal.alarm(0)
        arch.save(CKPT)
        line = dict(gen=arch.gen, t=round(time.time() - t0, 1),
                    best_q=round(max(quality(f, cw) for _, f, *_ in arch._meta.values()), 4),
                    cells=len(arch._meta))
        with open(LOG, "a") as fh:
            fh.write(json.dumps(line) + "\n")
        print(line)
        if arch.gen % 5 == 0:
            l4_tick(arch)
            best = max(arch._meta.values(), key=lambda m: quality(m[1], cw))[0]
            pool_q = cur.refresh(best, cw)
            from core import lingua
            weak, wq = min(pool_q.items(), key=lambda kv: kv[1])
            try:
                lingua.request_knowledge(best, "考卷 %s q=%s 当前最弱,请教学相关但新的知识" % (weak, wq))
            except Exception as e:
                print("知识索取失败(gen%d, 降级不阻断循环): %s" % (arch.gen, str(e)[:120]))
        cap = int(os.environ.get("SI_GENS", "0"))
        if cap and arch.gen >= cap:
            break
    return 0


if __name__ == "__main__":
    sys.exit(main())
