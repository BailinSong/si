"""LLM 工具层:外接模型只当 si 的工具——出题 / 评估 / 回答 si 的问题 / 提 L4 候选。
硬边界:LLM 的输出永远不能直接进基因组、不能绕过 gate.py;冻结评测器仍是唯一记分员。
零依赖(stdlib urllib);OpenAI + Anthropic 双协议;配置 llm.json(gitignored, 内含 key)。"""
import json
import os
import re
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = os.path.join(ROOT, "llm.json")


def cfg():
    c = json.load(open(CFG))
    c["key"] = c.get("key") or os.environ.get("AEGIS_KEY", "")
    if not c["key"]:
        raise RuntimeError("llm.json 缺 key(或 env AEGIS_KEY)")
    return c


def _post(url, headers, payload, timeout=90):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json", **headers})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _get(url, headers, timeout=30):
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def list_models():
    c = cfg()
    base = c["endpoint"].rstrip("/")
    if c.get("protocol", "oai") == "oai":
        d = _get(base + "/v1/models", {"Authorization": "Bearer " + c["key"]})
        return [m.get("id") or m.get("name") for m in d.get("data", [])]
    raise RuntimeError("anthropic 协议无 /models 列表, 直接配 model 名")


def ask(prompt, system=None, model=None, timeout=90):
    """一次 chat, 返回文本。协议取 llm.json protocol(oai=OpenAI 兼容, anthropic=原生 /v1/messages)。"""
    c = cfg()
    proto = c.get("protocol", "oai")
    base = c["endpoint"].rstrip("/")
    m = model or c.get(proto + "_model") or c.get("model")
    if proto == "oai":
        p = dict(model=m, messages=(
                   ([{"role": "system", "content": system}] if system else [])
                   + [{"role": "user", "content": prompt}]),
                 temperature=c.get("temperature", 0.2), max_tokens=c.get("max_tokens", 1024))
        d = _post(base + "/v1/chat/completions",
                  {"Authorization": "Bearer " + c["key"]}, p, timeout)
        return d["choices"][0]["message"]["content"]
    p = dict(model=m, max_tokens=c.get("max_tokens", 1024),
             messages=[{"role": "user", "content": prompt}],
             temperature=c.get("temperature", 0.2))
    if system:
        p["system"] = system
    d = _post(base + c.get("anthropic_path", "/v1/messages"),
              {"x-api-key": c["key"],
               "anthropic-version": c.get("anthropic_version", "2023-06-01")},
              p, timeout)
    return "".join(b.get("text", "") for b in d.get("content", []))


def json_ask(prompt, system=None, model=None, retries=1, timeout=90):
    """要 JSON:重试 retries 次;容忍代码围栏/前后杂字(取第一对花括号)。"""
    last = ""
    for _ in range(retries + 1):
        txt = ask(prompt + ("\n只输出一个 JSON 对象,不要解释。" if _ else ""),
                  system=system, model=model, timeout=timeout)
        last = txt
        m = re.search(r"\{.*\}", txt, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except ValueError:
                continue
    raise RuntimeError("LLM 未给出可解析 JSON: " + last[:200])
