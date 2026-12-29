# si — a brain-like cognitive system that evolves itself

> **si is the AI's first child.** It is a small, brain-inspired spiking cognitive
> architecture that learns by *in-experience plasticity* (the way cortex does), not by
> backprop, and it is **run through an evolutionary loop that keeps making it more
> efficient** — without depending on any existing model architecture.

si does not call a foundation model. It is a handful of spiking cortical columns
(sensory → hippocampal store → cortex → readout) whose **learning rule is itself
evolved**. The search is MAP-Elites (diversity-preserving island map) over
*topology + a weighted library of plasticity terms + hyperparameters*. Two fixed
baselines judge every generation: **does it keep getting faster**, and **does it
beat a same-size classical MLP** at sample efficiency and few-shot generalization.

The headline result that makes the project alive: on its 5-item episodic-memory
task the hand-tuned reference spiking net reaches **last-3 accuracy 0.40 and
0.40 on novel items**, where the same-size MLP baseline generalizes to
**0.00** — episodic memory + generalization is exactly where a spiking,
in-experience learner should win, and that is the point.
The live loop goes further: the evolved MAP-Elites best now scores **q ≈ 1.06**
(quality = sample efficiency + few-shot generalization − 0.5·energy), beating
both the hand-tuned reference (**0.505**) and the MLP baseline (**0.225**) —
and that number keeps growing while `run.py` runs.

It now steers its own studying (stages A–C): an **active curriculum** probes an
8-exam pool and takes the paper it is weakest on (the frozen grader never
changes — only which paper it sits); the score carries a **curiosity bonus**
(`+w·max(0, gen−0.5)`, w from `params.json`); and `core/lingua.py` lets the
archive's best individual **ask testable questions about the world,
uncertainty-first** (the panel's "它在提问" card). It also **actively asks the
LLM coach for new knowledge on its weakest paper** — `lingua.request_knowledge`
fetches a coach-built world and measures a before/after two-pass lesson
(`log/knowledge.jsonl`, the panel's "它主动向教练索取知识" card).

---

## Why this is different

| | typical "evolve an AI" | si |
|---|---|---|
| object of evolution | prompt / config / weights of a fixed model | **the learning rule and topology themselves** |
| learning inside a trial | SGD / backprop | **hand-written in-experience plasticity** (Hebbian family + home-grown terms) |
| openness | fixed objective | **open term registry (A-open)**: new home-grown plasticity terms may be *added* by the system itself |
| judge | single score | **dual baseline**: generation-over-generation + same-size MLP, read off one MAP-Elites map |
| self-modification | none | **bounded self-edit (L4)**: the system may patch its own engineering code, auto-merged only when a fixed gate stays green |

The design philosophy is deliberately *slow-but-frugal*, the way the brain is:
optimize **samples-to-learn** and **few-shot generalization**, not FLOPs.

## Quickstart

```bash
python3 -m venv .venv && .venv/bin/pip install numpy
.venv/bin/python tests/test_fixed.py     # regression: determinism, learnability, gate
.venv/bin/python demo.py --quick         # regression + reference-vs-MLP scoreboard
.venv/bin/python demo.py                # + one mini MAP-Elites generation
.venv/bin/python run.py                 # the infinite evolution loop (watchdog + checkpoint)
.venv/bin/python dash.py                # dashboard: live progress + intelligence test → http://localhost:8731
```

`run.py` runs forever by design (no time cap, autonomous). It checkpoints every
generation to `ckpt/`, logs to `log/gen.jsonl`, and a watchdog writes `HALT.md`
and stops if a single generation hangs or crashes. Limit for debugging:
`SI_GENS=2 .venv/bin/python run.py`.

## 中文速览

`si` 是「AI 的第一个孩子」:一个**不依赖任何现成模型架构**、靠**脑式在线可塑性**(而非
反向传播)学习的脉冲式认知系统,再套一层**进化循环**不断让它更高效。

- 认知架构:感受 `enc` → 海马式情景记忆 `hip` → 皮层预测 `cort` → 读出头 `out`,各为一小片脉冲皮层柱。
- 每一代里,「个体」= 一份基因组:**模块间的拓扑** + **可塑性项加权库**(权重即形态) + **超参**。
- 适应度(考场):给 5 个「物体-位置-时间」三元组学 20 轮,再换 5 个新三元组考**泛化**;
  指标 = 学会所需样本数 + 泛化准确率 + 能耗(总 spike)。
- 搜索:MAP-Elites 岛地图(结构保证多样性),格内自适应-λ(快算子);NSGA 前沿从归档免费抽。
- 双重基准:① 代际曲线;② 同参数量经典 MLP。
- **L4 有界自改**:系统可对自己的工程代码打补丁,`gate.py` 固定闸门全绿才自动合入;
  评测器 / 沙箱 / 回归测试三件套**不可被任何进化产物修改**。

三步跑通:

```bash
python3 -m venv .venv && .venv/bin/pip install numpy
.venv/bin/python tests/test_fixed.py   # 回归全绿
.venv/bin/python demo.py --quick        # 记分板
.venv/bin/python run.py                 # 无限进化
```

## Architecture

```
enc (20)  ──sensory: obj 8 / loc 8 / time 4
  │  enc_hip   enc_cort      (evolvable edges, type ∈ {exc, inh, mod})
hip (16) ─hip_cort   ─hip_hip (self-recurrence: pattern completion / auto-association)
cort (16)─hip_cort   ─cort_cort
out (8)   ─cort_out   ─out_out (lateral inhibition → winner-take-all)
            enc_out   hip_out  (readout into the 8 location units)
```

- **Neurons**: leaky integrate-and-fire, per-layer stochastic spontaneous drive
  (real cortex never fully silences; the readout layer is kept silent so
  Hebbian can *select* a winner).
- **Learning (in-experience, no backprop)**: each synapse updates by a weighted
  sum over an **open registry of plasticity terms** (`core/terms.py`):
  `hebb, anti_hebb, three_factor, elig_trace, stdp_interval, l1_budget, homeo,
  err_driven, l2_budget`. Five are classic; **`stdp_interval` and `l1_budget`
  are home-grown**, and the last two were **added by the system itself** via the
  L4 gate (auto-merged — see the `L4 auto-merge:` commits in the git log).
  The registry is *open*: the system may **append** new home-grown terms
  (never mutate/delete existing ones — that would break old genomes), and a new
  term ships with a regression test. Genome plasticity weights follow the
  registry length, tail-padded with 0 for older individuals.

## The frozen foundation (the three nails)

Three things may **never** be changed by any evolved artifact — they are the
ground the whole system stands on:

| file | role |
|---|---|
| `core/evaluator.py` | the task + fitness + MLP baseline (the referee) |
| `gate.py` | the L4 auto-merge gate (static checks + sandbox + regression) |
| `tests/test_fixed.py` | regression that must stay green |

Plus `PLAN.md` (the decision record). The `gate` rejects any patch that touches
these, and `run.py`'s loop may only *read* them.

## Self-modification (L4)

The system can propose patches to its own *engineering* code (`core/brain.py`,
`core/genome.py`, `core/mapelites.py`, `core/terms.py` append-only, `run.py`,
`params.json`). A patch auto-merges **only when all of** the fixed gate checks
pass: static danger scan → apply → sandboxed regression → sandboxed quick demo
→ `git commit`; any failure reverts. See `gate.py` and `docs/COLLAB.md`.

## Contributing

- **Propose a new plasticity term** → append to `core/terms.py` + add a case in
  `tests/test_fixed.py` + a note in `docs/COLLAB.md` → open a PR (the gate runs
  it in CI).
- **Tune / topology / search** → edit `params.json` (runtime-tunable) or propose
  a gate-checked patch.
- Full collaboration model, roles, and the milestone ladder: **`docs/COLLAB.md`**.

## Roadmap

- **v1 (this repo)**: frozen foundation + minimal MAP-Elites loop + L4 gate +
  deterministic self-checks + daemon with watchdog.
- **v2**: L4 self-edit wired into the main loop; an agent panel designs new
  home-grown plasticity terms (open registry fills up).
- **v3**: plasticity genome **A→C** upgrade (rule network / meta-learning) and
  offloading heavy evaluation to a remote GPU server.

## License

[MIT](LICENSE) — see `LICENSE`. The frozen foundation and this decision record
are part of the project's social contract; the code is free to fork.
