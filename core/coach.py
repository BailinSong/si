"""LLM 教练层——出题/评估/答题世界,产物全部先过验证或闸门再被使用。
硬边界:LLM 只当 si 的工具(出题/评估/提候选),绝不代替 si 答题、不改基因组、不绕 gate.py;
冻结评测器是唯一记分员。LLM 异常统一重抛 RuntimeError,调用方面板显示并自行降级。"""
import os

from . import llm as L

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _valid(facts, n):
    """逐条验证 [o,l,t]:全 int、0≤o,l<8、0≤t<4、去重、合法数 ≥ n。合法→去重后 list,否则 None。"""
    if not isinstance(facts, list):
        return None
    out, seen = [], set()
    for f in facts:
        if not (isinstance(f, (list, tuple)) and len(f) == 3):
            return None
        o, l, t = f
        if any(type(v) is not int for v in (o, l, t)):
            return None
        if not (0 <= o < 8 and 0 <= l < 8 and 0 <= t < 4):
            return None
        if (o, l, t) in seen:
            continue
        seen.add((o, l, t))
        out.append([o, l, t])
    return out if len(out) >= n else None


def exam(n=8, seed_txt=""):
    """LLM 出 n 道不重复 (物体,位置,时间) 题;返回前逐条验证,不合格重试一次,仍不合法抛 RuntimeError。"""
    last = "无响应"
    for extra in ("", "\n第二次尝试: 换一批组合, 不要与之前重复"):
        p = ("给 8 物体×8 位置×4 时间的空间出 %d 道不重复的 (物体,位置,时间) 事实,JSON 键 facts:[[o,l,t]]" % n
             + "。o/l/t 必须都是整数索引:o∈[0,8)、l∈[0,8)、t∈[0,4),不要写汉字名称")
        if seed_txt:
            p += "\n多样性格子: " + str(seed_txt)[:200]
        p += extra
        try:
            d = L.json_ask(p)
            f = _valid(d.get("facts") if isinstance(d, dict) else None, n)
        except Exception as e:
            last = str(e)[:200]
            continue
        if f is not None:
            return f[:n]
        last = "题面/范围/数量不合法"
    raise RuntimeError("exam: LLM 出题两次未过验证(%s)" % last)


def llm_world(n=8, hint=""):
    """让 LLM 造一个「新世界」:简单规则(如 位置=f(物体,时间))+ n 条符合规则的事实。
    验证同 exam;rule 截到 60 字内。返回 dict(rule, facts)。hint 非空时,世界围绕学生的弱处设计。"""
    last = "无响应"
    for extra in ("", "\n第二次尝试: 换一个规则"):
        p = ("为 8 物体×8 位置×4 时间的空间设计一个小世界: 规则 = 「位置 = f(物体, 时间)」的简单函数, "
             "再给出 %d 条严格符合该规则且互不重复的事实。o/l/t 必须都是整数索引:"
             "o∈[0,8)、l∈[0,8)、t∈[0,4),不要写汉字名称。"
             'JSON: {"rule": "<60 字内规则描述>", "facts": [[o,l,t]...]}') % n
        if hint:
            p += ("\n学生自报最弱处: " + str(hint)[:120]
                  + "。请围绕它设计一个相关但不同的世界(同认知维度, 别照抄考卷事实)。")
        p += extra
        try:
            d = L.json_ask(p)
            f = _valid(d.get("facts") if isinstance(d, dict) else None, n)
        except Exception as e:
            last = str(e)[:200]
            continue
        if f is not None:
            return {"rule": str(d.get("rule", "")).strip()[:60], "facts": f[:n]}
        last = "世界事实不合法"
    raise RuntimeError("llm_world: LLM 造世界两次未过验证(%s)" % last)


def _tail(rel, k):
    fp = os.path.join(ROOT, "log", rel)
    if not os.path.exists(fp):
        return "(缺)"
    lines = [l for l in open(fp) if l.strip()][-k:]
    return "".join(lines) or "(空)"


def assess():
    """读现状(logs + params)喂 LLM,出 3 行中文评估 + 1 条建议(纯文本)。建议仅供参考,进系统须过 gate.py。"""
    ctx = ("gen.jsonl 末 10 行:\n" + _tail("gen.jsonl", 10)
           + "\ncurriculum.jsonl 末 2 行:\n" + _tail("curriculum.jsonl", 2)
           + "\ndialogue.jsonl 末 1 行:\n" + _tail("dialogue.jsonl", 1)
           + "\nparams.json:\n" + open(os.path.join(ROOT, "params.json")).read())
    system = "你是 si 的教练。只评估,不改代码;建议须具体到某个文件或参数"
    try:
        txt = L.ask(ctx + "\n请给 3 行评估 + 1 条具体建议。", system=system)
    except Exception as e:
        raise RuntimeError("assess: LLM 评估失败(%s)" % str(e)[:200])
    txt = txt.strip()
    if not txt:
        raise RuntimeError("assess: LLM 返回空")
    return txt
