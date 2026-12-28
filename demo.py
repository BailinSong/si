"""自检:回归全绿 → 记分板(参考基因组 vs 同参数量 MLP)→ 可选 mini MAP-Elites。
python demo.py            回归 + 记分板 + 8 格 mini 进化一步(慢,~几分钟)
python demo.py --quick    回归 + 记分板(快,~几十秒)"""
import os
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
PY = os.path.join(ROOT, ".venv", "bin", "python")
CKPT = os.path.join(ROOT, "ckpt", "mini.npz")


def tests_ok():
    r = subprocess.run([PY, "-I", os.path.join(ROOT, "tests", "test_fixed.py")],
                       cwd=ROOT, capture_output=True, text=True)
    return r.returncode == 0, (r.stdout + r.stderr)[-800:]


def scoreboard():
    from core.genome import REFERENCE
    from core.mapelites import quality
    from core.evaluator import fitness, mlp_point
    mlp = mlp_point()
    ref = fitness({k: np.array(v) for k, v in REFERENCE.items()}, 34)
    print("MLP point : eff=%.3f gen=%.2f cost=%.2f" % (mlp["eff"], mlp["gen"], mlp["cost"]))
    print("reference : eff=%.3f gen=%.2f cost=%.3f (q=%.3f vs mlp q=%.3f)"
          % (ref["eff"], ref["gen"], ref["cost"], quality(ref), quality(mlp)))
    return mlp


def mini_evolve():
    from core.mapelites import Archive
    rng = np.random.default_rng(int(time.time()) & 0x7FFFFFFF)
    arch = Archive.load(CKPT, rng)
    if arch is None:
        arch = Archive(rng)
    arch.cells = (2, 2, 2)  # 8 格 mini,不碰共享 params.json
    if not arch._meta:
        arch.spawn(rng)
    t0 = time.time()
    arch.step(rng)
    arch.save(CKPT)
    print("mini gen%d in %.0fs (8 cells)" % (arch.gen, time.time() - t0))


def main(quick, no_regress):
    if no_regress:
        print("regression: skipped (--no-regress; gate already ran it)")
    else:
        ok, log = tests_ok()
        if not ok:
            print("REGRESSION FAILED:\n" + log)
            return 1
        print("regression: FIXED OK")
    scoreboard()
    if not quick:
        mini_evolve()
    print("SI OK")
    return 0


if __name__ == "__main__":
    _a = sys.argv
    sys.exit(main("--quick" in _a, "--no-regress" in _a))
