# Contributing to si

si is a **self-evolving, brain-like cognitive system** (see `README.md`).
It is open for anyone to contribute — new home-grown plasticity terms, better
topologies, search tweaks, offloaded evaluation. One rule above all:

> **The frozen foundation never changes through normal contribution.**
> `core/evaluator.py`, `gate.py`, `tests/test_fixed.py` (and `PLAN.md`) are the
> referee and the gate. You may propose a *patch* to the engineering code; it is
> auto-merged only when that fixed gate stays green.

## Ground rules

- **You may edit** (L4 zone): `core/brain.py`, `core/genome.py`,
  `core/mapelites.py`, `core/terms.py` (**append-only** — add new terms, never
  change/delete existing ones), `run.py`, `params.json`.
- **You may not edit**: `core/evaluator.py`, `gate.py`, `tests/test_fixed.py`,
  `PLAN.md`. PRs touching these are rejected by the gate.

## How to add a plasticity term (the main way to contribute)

1. `core/terms.py`: append a `dict(name=..., fn=...)` to `TERMS`. `fn(ctx)` takes a
   context dict (`ypre, yq, elig, ap, aq, w, w0, n_mod`) and returns a ΔW of shape
   `(SIZE[pre], SIZE[post])`.
2. `tests/test_fixed.py`: add a regression case exercising the new term (and the
   learnability check still passing).
3. `docs/COLLAB.md`: one line on what the term does and why it is home-grown.
4. Open a PR. CI runs the fixed gate; green = auto-merge.

Full protocol, roles, and the milestone ladder: **`docs/COLLAB.md`**.

## Local loop

```bash
python3 -m venv .venv && .venv/bin/pip install numpy
.venv/bin/python tests/test_fixed.py      # must be green
.venv/bin/python demo.py --quick          # scoreboard
.venv/bin/python gate.py your.patch.json  # gate-check a proposed patch
```
