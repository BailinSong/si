"""L4 提议层:看归档状态,产出 patch.json(经固定闸门全绿才自动合入)。L4 可改区。
顺序:先按序启用候选项(一次一个),候选耗尽后调 params.json 旋钮。"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TERMS_FILE = os.path.join(ROOT, "core", "terms.py")
PARAMS_FILE = os.path.join(ROOT, "params.json")


def unused_candidates():
    from .candidate_terms import CANDIDATES
    src = open(TERMS_FILE).read()
    return [c for c in CANDIDATES if c["name"] not in src]


def term_patch(c):
    return {"desc": "L4 term: activate %s — %s" % (c["name"], c["note"][:50]),
            "edits": [{"file": "core/terms.py",
                      "old": "# L4-APPEND",
                      "new": "# L4-APPEND\n" + c["src"]}]}


def knob_patch(arch):
    stalls = [m[4] for m in arch._meta.values()] or [0]
    stall = int(max(stalls))
    p = json.load(open(PARAMS_FILE))
    old = open(PARAMS_FILE).read().strip()
    if stall >= 4 and p.get("sigma0", 0.25) < 0.44:
        p["sigma0"] = round(float(p.get("sigma0", 0.25)) + 0.1, 3)
    elif stall >= 8 and p.get("candidates", 2) < 4:
        p["candidates"] = int(p.get("candidates", 2)) + 1
    else:
        return None
    return {"desc": "L4 knob: stall=%d -> %s" % (stall, p),
            "edits": [{"file": "params.json", "old": old,
                       "new": json.dumps(p, ensure_ascii=False)}]}


def propose(arch):
    for c in unused_candidates():
        return term_patch(c)
    return knob_patch(arch)
