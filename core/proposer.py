"""L4 提议层:看归档状态,产出 patch.json(经固定闸门全绿才自动合入)。L4 可改区。
顺序:先按序启用候选项(一次一个),候选耗尽后调 params.json 旋钮。
候选源:确定性 candidate_terms + LLM 通道(log/llm_candidates.json,默认关)——
LLM 候选与确定性候选走完全相同的 gate.py 闸路,不开后门。"""
import ast
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TERMS_FILE = os.path.join(ROOT, "core", "terms.py")
PARAMS_FILE = os.path.join(ROOT, "params.json")
LLM_CANDS_FILE = os.path.join(ROOT, "log", "llm_candidates.json")
REJECTED_FILE = os.path.join(ROOT, "log", "llm_rejected.json")


def _rejected_names():
    """被拒候选墓碑:被固定 gate.py 否决过的候选名。记录后不再重提,
    治「一个坏候选让 L4 原地打转 N 代」的循环(闸门否决=不合并, 但提案层须记住别再来)。"""
    if not os.path.exists(REJECTED_FILE):
        return set()
    try:
        d = json.load(open(REJECTED_FILE))
        return set(d) if isinstance(d, list) else set()
    except ValueError:
        return set()


def mark_rejected(name):
    """gate 否决某具名候选后调用:写进墓碑, unused_candidates() 从此跳过它。"""
    if not name:
        return
    names = _rejected_names()
    if name in names:
        return
    names.add(name)
    with open(REJECTED_FILE, "w") as f:
        json.dump(sorted(names), f, ensure_ascii=False)


def _llm_candidates():
    """LLM 候选池;文件不存在/坏 → [](旧行为不变)。"""
    if not os.path.exists(LLM_CANDS_FILE):
        return []
    try:
        d = json.load(open(LLM_CANDS_FILE))
        return d if isinstance(d, list) else []
    except ValueError:
        return []


def unused_candidates():
    from .candidate_terms import CANDIDATES
    src = open(TERMS_FILE).read()
    rej = _rejected_names()
    out = [c for c in CANDIDATES if c["name"] not in src and c["name"] not in rej]
    used = {c["name"] for c in out}
    for c in _llm_candidates():
        n = c.get("name")
        if n and n not in src and n not in used and n not in rej:
            used.add(n)
            out.append(c)
    return out


def llm_candidate(arch):
    """LLM 候选源(自迭代通道):默认关——params.json "llm_propose" 为真且 llm.json 存在才工作。
    LLM 按 err_driven 风格提一个**新可塑性项**(只用 ctx 键 ypre,yq,elig,ap,aq,w,w0,n_mod),
    静态自检(ast.parse / 命名不与现有项冲突 / src 含 TERMS.append)后追加进 log/llm_candidates.json
    (重名跳过)。后续经 unused_candidates + term_patch 走与确定性候选完全相同的 gate.py 闸路。"""
    p = json.load(open(PARAMS_FILE))
    if not p.get("llm_propose"):
        return None
    if not os.path.exists(os.path.join(ROOT, "llm.json")):
        return None
    from . import llm as L
    gens = [l for l in open(os.path.join(ROOT, "log", "gen.jsonl")) if l.strip()][-10:]
    stalls = "; ".join("%s stall %d" % (list(m), meta[4]) for m, meta in arch._meta.items()) or "无"
    system = ("你是 si 的 L4 自迭代提议者。提一个新可塑性项,风格照 candidate_terms.py 的 err_driven: "
              "Python 函数 _<name>(c),c 只有键 ypre, yq, elig, ap, aq, w, w0, n_mod(numpy), "
              "返回 dW 张量形状 (pre,post),可用 np。src 须含一行 "
              'TERMS.append(dict(name="<name>", fn=_<name>))。'
              'JSON: {"name": "蛇形名", "note": "<一行中文说明>", "src": "<完整代码>"}')
    try:
        d = L.json_ask("最近 10 代:\n" + "".join(gens) + "\n各 cell stall:\n" + stalls +
                       "\n请提一个新可塑性项。", system=system)
    except Exception as e:
        raise RuntimeError("llm_candidate: LLM 失败(%s)" % str(e)[:200])
    name = str(d.get("name", "")).strip()
    note = str(d.get("note", "")).strip()
    src = str(d.get("src", "")).strip()
    if not name:
        raise RuntimeError("llm_candidate: LLM 未给名字")
    try:
        ast.parse(src)
    except SyntaxError as e:
        raise RuntimeError("llm_candidate: src 语法错误(%s)" % str(e.msg)[:80])
    if "TERMS.append" not in src:
        raise RuntimeError("llm_candidate: src 缺 TERMS.append")
    taken = set(re.findall(r'name="(\w+)"', open(TERMS_FILE).read()))
    from .candidate_terms import CANDIDATES
    taken |= {c["name"] for c in CANDIDATES}
    taken |= {c.get("name") for c in _llm_candidates() if c.get("name")}
    taken |= _rejected_names()  # 被拒过的名字不再让 LLM 重造
    if name in taken:  # 冲突换名一次
        name += "_2"
        src = src.replace(name[:-2], name)
    arr = _llm_candidates()
    if not any(c.get("name") == name for c in arr):  # 重名跳过
        arr.append(dict(name=name, note=note, src=src))
        with open(LLM_CANDS_FILE, "w") as f:
            json.dump(arr, f, ensure_ascii=False, indent=1)
    return dict(name=name, note=note, src=src)


def term_patch(c):
    return {"desc": "L4 term: activate %s — %s" % (c["name"], c["note"][:50]),
            "cand_name": c["name"],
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
    # LLM 自迭代通道: llm_propose 关着 → 直接 None; LLM 失败不得杀死主循环, 回退旋钮
    try:
        out = llm_candidate(arch)
    except Exception:
        out = None
    if out:
        return term_patch(out)
    return knob_patch(arch)
