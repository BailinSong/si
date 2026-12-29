"""si 面板:盯进化进度 + 考 si 的智能。
用法: .venv/bin/python dash.py   →  浏览器开 http://localhost:8731
零第三方依赖(stdlib + numpy + 项目 core);只读地基,不碰进化循环的状态。
  进度: log/gen.jsonl + ckpt/last.npz + git log + run.py 存活
  测试: 固定评测器同种子三方对照(进化最优 vs 手调参考 vs 同参数量 MLP)"""
import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
PORT = int(os.environ.get("SI_DASH_PORT", "8731"))
CKPT = os.path.join(ROOT, "ckpt", "last.npz")
LOG = os.path.join(ROOT, "log", "gen.jsonl")


def loop_alive():
    try:
        return subprocess.run(["pgrep", "-f", "Python run\\.py"],
                              capture_output=True, timeout=5).returncode == 0
    except Exception:
        return None


def _last_jsonl(path):
    """取 jsonl 最后一行可解析的 dict(末行可能正被写一半);无文件/无有效行 → None。"""
    if not os.path.exists(path):
        return None
    with open(path) as f:
        lines = [l for l in f if l.strip()]
    for l in reversed(lines):
        try:
            return json.loads(l)
        except ValueError:
            continue
    return None


def get_state():
    st = {"alive": loop_alive(), "halt": os.path.exists(os.path.join(ROOT, "HALT.md"))}
    series = []
    if os.path.exists(LOG):
        with open(LOG) as f:
            series = [json.loads(l) for l in f if l.strip()]
    st["series"] = series[-400:]
    last = series[-1] if series else {}
    for k in ("gen", "best_q", "cells", "t"):
        st[k] = last.get(k)
    try:
        st["commits"] = subprocess.run(["git", "log", "--oneline", "-8"], cwd=ROOT,
                                       capture_output=True, text=True, timeout=10).stdout.splitlines()
    except Exception:
        st["commits"] = []
    try:
        st["n_patches"] = len([p for p in os.listdir(os.path.join(ROOT, "log"))
                               if p.startswith("l4_patch_")])
    except Exception:
        st["n_patches"] = 0
    try:
        st["params"] = json.load(open(os.path.join(ROOT, "params.json")))
    except Exception:
        st["params"] = {}
    st["dialogue"] = _last_jsonl(os.path.join(ROOT, "log", "dialogue.jsonl"))
    st["curriculum"] = _last_jsonl(os.path.join(ROOT, "log", "curriculum.jsonl"))
    st["knowledge"] = _last_jsonl(os.path.join(ROOT, "log", "knowledge.jsonl"))
    return st


def load_archive():
    import numpy as np
    from core.mapelites import Archive
    rng = np.random.default_rng(0)
    for _ in range(6):
        try:
            a = Archive.load(CKPT, rng)
            if a is not None:
                return a
            break
        except Exception:
            time.sleep(1.5)  # 循环正在写 npz(6KB, 毫秒级竞争), 稍等重试
    raise RuntimeError("ckpt/last.npz 暂不可读(进化循环可能正在写)")


_test_lock = threading.Lock()


def run_test(seed):
    import numpy as np
    from core.mapelites import quality
    from core.evaluator import fitness, mlp_point
    from core.genome import REFERENCE
    arch = load_archive()
    best_b, cell = max(arch._meta.items(), key=lambda kv: quality(kv[1][1]))
    g = {k: v.copy() for k, v in cell[0].items()}
    t0 = time.time()
    fb = fitness(g, seed)
    t1 = time.time()
    fr = fitness({k: np.array(v) for k, v in REFERENCE.items()}, seed)
    fm = mlp_point()
    rows = [
        {"name": "进化最优 (gen %d, 格%s)" % (arch.gen, list(best_b)),
         "eff": round(fb["eff"], 3), "gen": round(fb["gen"], 3), "cost": round(fb["cost"], 3),
         "q": round(quality(fb), 4), "secs": round(t1 - t0, 1), "detail": fb["detail"]},
        {"name": "手调参考 (同种子)",
         "eff": round(fr["eff"], 3), "gen": round(fr["gen"], 3), "cost": round(fr["cost"], 3),
         "q": round(quality(fr), 4)},
        {"name": "同参数量 MLP 对照 (固定)",
         "eff": round(fm["eff"], 3), "gen": round(fm["gen"], 3), "cost": round(fm["cost"], 3),
         "q": round(quality(fm), 4)},
    ]
    return {"seed": seed, "arch_gen": arch.gen, "cells": len(arch._meta),
            "total_secs": round(time.time() - t0, 1), "rows": rows}


def run_dialogue(n):
    """让存档最优个体「提问」n 条(好奇采样);复用 _test_lock 由路由持有。"""
    from core.mapelites import quality
    from core import lingua
    arch = load_archive()
    _best, cell = max(arch._meta.items(), key=lambda kv: quality(kv[1][1]))
    g = {k: v.copy() for k, v in cell[0].items()}
    return lingua.dialogue(g, n_q=n)


def run_exam(n):
    """AI 教练出题(训练外):coach.exam LLM 出题 → 存档最优个体逐条 predict;不计进化分。"""
    from core.mapelites import quality
    from core import lingua, coach
    arch = load_archive()
    _best, cell = max(arch._meta.items(), key=lambda kv: quality(kv[1][1]))
    g = {k: v.copy() for k, v in cell[0].items()}
    facts = coach.exam(n)
    rows = []
    for (o, l, t) in facts:
        p, _ = lingua.predict(g, (o, l, t))
        pred = int(p.argmax())
        rows.append({"o": o, "t": t, "pred": pred, "true": l, "hit": pred == l})
    acc = round(sum(r["hit"] for r in rows) / len(rows), 3) if rows else 0.0
    return {"exam": facts, "rows": rows, "acc": acc}


def run_assess():
    """AI 教练看现状:3 行评估 + 1 条建议(仅供参考,进系统须过 gate.py)。"""
    from core import coach
    return {"text": coach.assess()}


PAGE = r"""<!doctype html><html lang=zh><head><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>si · 进化监控 & 智能测试</title>
<style>
:root{color-scheme:dark}
body{margin:0;background:#0d1117;color:#e6edf3;font:14px/1.5 -apple-system,"PingFang SC",sans-serif;padding:20px}
h1{font-size:18px;margin:0 0 4px}
.sub{color:#8b949e;font-size:12px;margin-bottom:16px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px;max-width:1080px}
.card{background:#161b22;border:1px solid #30363d;border-radius:10px;padding:14px}
.card h2{font-size:12px;color:#8b949e;margin:0 0 10px;letter-spacing:.5px}
.big{display:flex;gap:18px;flex-wrap:wrap}
.big b{font-size:24px;display:block}
.big span{color:#8b949e;font-size:12px}
.ok{color:#3fb950}.bad{color:#f85149}
svg{width:100%;height:150px;display:block}
button{background:#238636;color:#fff;border:0;border-radius:6px;padding:6px 14px;font-size:13px;cursor:pointer}
button:disabled{background:#21262d;color:#8b949e;cursor:default}
input[type=number]{width:70px;background:#0d1117;color:#e6edf3;border:1px solid #30363d;border-radius:6px;padding:5px}
table{width:100%;border-collapse:collapse;font-size:13px;margin-top:10px}
td,th{padding:5px 6px;text-align:right;border-bottom:1px solid #21262d}
th:first-child,td:first-child{text-align:left}
tr.best td{color:#58a6ff;font-weight:600}
pre{font-size:11px;color:#8b949e;white-space:pre-wrap;word-break:break-all;margin:6px 0 0}
#busy{color:#8b949e;font-size:12px}
</style></head><body>
<h1>si — 进化的孩子</h1>
<div class=sub>少样本情景记忆 · 脑式在线可塑性 · 进化搜索 | 「考它一下」= 固定评测器同种子三方对照,进化产物改不了考卷</div>
<div class=grid>
<div class=card><h2>进化进度(3 秒自动刷新)</h2>
<div class=big>
<div><span>代数</span><b id=gen>…</b></div>
<div><span>最优 q</span><b id=q>…</b></div>
<div><span>格子</span><b id=cells>…</b></div>
<div><span>单代 秒</span><b id=tt>…</b></div>
<div><span>循环</span><b id=alive class=ok>…</b></div>
</div>
<svg id=chart viewBox="0 0 600 150" preserveAspectRatio=none></svg>
<div id=curric class=sub style="margin-top:6px"></div>
</div>
<div class=card><h2>考它一下(确定性 · 换种子换题)</h2>
<div id=curio class=sub style="margin-bottom:8px"></div>
种子 <input id=seedin type=number value=34 min=0 max=99999>
<button id=go>开考</button>
<span id=busy></span>
<div id=testout></div>
</div>
<div class=card><h2>它在提问(好奇采样)</h2>
<button id=ask>让它提问</button>
<span id=dlgbusy class=sub></span>
<div id=dlgout></div>
<div id=dlghint class=sub style="margin-top:6px"></div>
</div>
<div class=card><h2>它主动向教练索取知识(最弱处)</h2>
<div id=knowout class=sub>…</div>
<div class=sub style="margin-top:6px">每个 L4 tick 它按自身最弱处请教练造一节新课;学前/学后=两遍回放对照,只写日志,不计进化分</div>
</div>
<div class=card><h2>AI 教练出题(训练外)</h2>
<button id=ex>出题考它</button>
<span id=exbusy class=sub></span>
<div id=exout></div>
<div class=sub style="margin-top:6px">训练外考卷,不计入进化分(记分只认冻结评测器)</div>
</div>
<div class=card><h2>AI 评估</h2>
<button id=as>请教练看</button>
<span id=asbusy class=sub></span>
<div id=asout></div>
<div class=sub style="margin-top:6px">建议仅供参考,进系统须过 gate.py</div>
</div>
<div class=card><h2>系统动态(git / L4 自改)</h2>
<pre id=commits>…</pre>
<div class=sub id=patchinfo></div>
</div>
<div class=card><h2>搜索算子参数</h2><pre id=params>…</pre></div>
</div>
<script>
const $=id=>document.getElementById(id);
function chart(series){
  const s=(series||[]).slice(-300);
  if(s.length<2){$('chart').innerHTML='';return}
  const qs=s.map(p=>p.best_q), cs=s.map(p=>p.cells||0);
  const W=600,H=150,pad=8;
  const q0=Math.min(...qs),q1=Math.max(...qs),c0=Math.min(...cs),c1=Math.max(...cs);
  const X=i=>pad+i*(W-2*pad)/(s.length-1);
  const Yq=v=>H-pad-(q1===q0?0:(v-q0)/(q1-q0))*(H-2*pad);
  const Yc=v=>H-pad-(c1===c0?0:(v-c0)/(c1-c0))*(H-2*pad);
  const L=a=>a.map((v,i)=>X(i).toFixed(1)+','+v.toFixed(1)).join(' ');
  const dots=s.map((p,i)=>'<circle cx="'+X(i).toFixed(1)+'" cy="'+Yq(qs[i]).toFixed(1)+'" r="1.5" fill="#f85149"/>').join('');
  $('chart').innerHTML=
    '<polyline points="'+L(cs.map(v=>Yc(v)))+'" fill="none" stroke="#30363d" stroke-width="2"/>'+
    '<polyline points="'+L(qs.map(v=>Yq(v)))+'" fill="none" stroke="#f85149" stroke-width="2"/>'+
    dots+
    '<text x="8" y="'+(H-8)+'" fill="#8b949e" font-size="11">'+s[0].gen+'→'+s[s.length-1].gen+' 代 · 红=q('+q0.toFixed(3)+'~'+q1.toFixed(3)+') · 灰=格子数('+c0+'~'+c1+')</text>';
}
function curric(c){
  const el=$('curric');
  if(!c){el.innerHTML='';return}
  if(c.pool_q){ // probe 行: 8 卷池, 竖条高度∝q(最大 40px), 悬停看 seed
    const bars=Object.entries(c.pool_q).map(kv=>{
      const s=String(kv[0]), v=+kv[1]||0, h=Math.max(1,Math.round(Math.min(1,v)*40));
      return '<div title="seed '+s+' · q='+v.toFixed(3)+'" style="width:8px;height:'+h+'px;background:#3fb950;border-radius:2px"></div>';
    }).join('');
    el.innerHTML='<span>主动课表 · 8 卷池(竖条高度∝q):</span>'+
      '<div style="display:flex;gap:5px;align-items:flex-end;height:40px;margin-top:4px">'+bars+'</div>';
  } else { // pick 行: 只显文字
    el.innerHTML='当前考卷 seed='+(c.es!=null?c.es:'-')+' · 弱点自评 '+(c.weakest_q!=null?c.weakest_q:'-')+'(8 卷池,主动课表)';
  }
}
function knowout(k){
  const el=$('knowout');
  if(!k){el.textContent='还没索取过 — 每个 L4 tick(每 5 代)它会自动按最弱处向教练要一节新课';return}
  const up=k.up>0.05?'升':(k.up<-0.05?'降':'平');
  el.textContent='最弱处「'+(k.hint||'-').slice(0,40)+'…」→ 教练教了「'+k.rule+'」 · 学前 '+(k.pre??0).toFixed(2)+' → 学后 '+(k.post??0).toFixed(2)+'('+up+')';
}
async function refresh(){
  let r;
  try{ r=await fetch('/api/state').then(x=>x.json()); }
  catch(e){ $('alive').textContent='面板离线'; $('alive').className='bad'; return; }
  $('gen').textContent=r.gen??'-';
  $('q').textContent=(r.best_q!=null?r.best_q.toFixed(4):'-');
  $('cells').textContent=r.cells??'-';
  $('tt').textContent=r.t??'-';
  $('alive').textContent=r.halt?'WATCHDOG HALT':(r.alive===false?'已停止':'运行中');
  $('alive').className=(r.halt||r.alive===false)?'bad':'ok';
  chart(r.series);
  $('commits').textContent=(r.commits&&r.commits.length)?r.commits.join('\n'):'无';
  $('patchinfo').textContent='L4 自动合并补丁 '+(r.n_patches??0)+' 个 · '+(r.halt?'⚠ 看门狗已挂起(HALT.md)':'循环正常');
  curric(r.curriculum);
  knowout(r.knowledge);
  const cw=(r.params&&r.params.curiosity_w!=null)?r.params.curiosity_w:0;
  $('curio').textContent='q 现含好奇心加成(+'+cw+'·max(0,gen-0.5)),curiosity_w 见参数卡';
  $('params').textContent=JSON.stringify(r.params||{}, null, 1);
  $('dlghint').textContent=r.dialogue?'':'它还没提问过 — 点「让它提问」,它先问自己最没把握的';
}
refresh(); setInterval(refresh,3000);
$('go').onclick=async()=>{
  const btn=$('go'); if(btn.disabled)return;
  btn.disabled=true;
  $('busy').textContent='开考中(约 30 秒: 三个考生各跑固定评测器)…';
  try{
    const t=await fetch('/api/test?seed='+encodeURIComponent($('seedin').value||'34')).then(async x=>{
      if(!x.ok){let m='HTTP '+x.status;try{m=(await x.json()).error||m}catch(_){}throw new Error(m)}
      return x.json();});
    const qs=t.rows.map(r=>r.q), order=qs.indexOf(Math.max(...qs));
    let html='<table><tr><th>考生</th><th>eff 学得</th><th>gen 泛化</th><th>cost 能耗</th><th>q 综合</th></tr>';
    t.rows.forEach((r,i)=>{
      html+='<tr'+(i===order?' class=best':'')+'><td>'+r.name+'</td><td>'+r.eff.toFixed(3)+
        '</td><td>'+r.gen.toFixed(3)+'</td><td>'+r.cost.toFixed(3)+'</td><td><b>'+r.q+'</b></td></tr>';
    });
    html+='</table>';
    const d=t.rows[0].detail;
    if(d) html+='<div class=sub>进化体: '+(d.reached?('第 '+d.hit+'/20 轮达标(滚动 5 轮≥80%)'):'未达 80% 滚动线(hit 记 '+d.hit+'/20 轮)')+' · 末三轮正确率 '+(d.last3??0).toFixed(2)+'</div>';
    const who=t.rows[order].name;
    html+='<div style="margin-top:8px;color:'+(who.indexOf('进化')===0?'#3fb950':'#d29922')+'">'+
      (who.indexOf('进化')===0?'✅ 进化最优领跑 q='+t.rows[order].q+' — 它的智能还在长':'⚠️ '+who+' 反超 q='+t.rows[order].q+' — 进化体还在追')+'</div>'+
      '<div class=sub>种子 '+t.seed+' · 用时 '+t.total_secs+'s · MLP 行为固定对照(不随种子变) · 评测器属冻结地基</div>';
    $('testout').innerHTML=html; $('busy').textContent='';
  }catch(e){ $('busy').textContent='测试失败: '+e.message; }
  btn.disabled=false;
};
$('ask').onclick=async()=>{
  const btn=$('ask'); if(btn.disabled)return;
  btn.disabled=true;
  $('dlgbusy').textContent='提问中(约 3 秒: 逐条世界事实读位置分布)…';
  try{
    const d=await fetch('/api/dialogue?n=8').then(async x=>{
      if(!x.ok){let m='HTTP '+x.status;try{m=(await x.json()).error||m}catch(_){}throw new Error(m)}
      return x.json();});
    let h='<table><tr><th>序</th><th>题(物体·时间)</th><th>它答</th><th>世界</th><th>对/✗</th><th>置信</th><th>不确定</th></tr>';
    d.qs.forEach((q,i)=>{
      h+='<tr><td>'+(i+1)+'</td><td>'+q.o+' · '+q.t+'</td><td>'+q.pred+'</td><td>'+q.true+'</td>'+
        '<td class="'+(q.hit?'ok':'bad')+'">'+(q.hit?'✓':'✗')+'</td><td>'+q.conf+'</td><td>'+q.ent+'</td></tr>';
    });
    h+='</table><div class=sub>8 问对 '+d.acc+' · 它先问的是它最没把握的(好奇采样)</div>';
    $('dlgout').innerHTML=h; $('dlgbusy').textContent='';
  }catch(e){ $('dlgbusy').textContent='提问失败: '+e.message; }
  btn.disabled=false;
};
$('ex').onclick=async()=>{
  const btn=$('ex'); if(btn.disabled)return;
  btn.disabled=true;
  $('exbusy').textContent='出题中(约 10 秒: LLM 出题 + 逐条作答)…';
  try{
    const e=await fetch('/api/exam?n=8').then(async x=>{
      if(!x.ok){let m='HTTP '+x.status;try{m=(await x.json()).error||m}catch(_){}throw new Error(m)}
      return x.json();});
    let h='<table><tr><th>序</th><th>题(物体·时间)</th><th>它答</th><th>世界</th><th>对/✗</th></tr>';
    e.rows.forEach((q,i)=>{
      h+='<tr><td>'+(i+1)+'</td><td>'+q.o+' · '+q.t+'</td><td>'+q.pred+'</td><td>'+q.true+'</td>'+
        '<td class="'+(q.hit?'ok':'bad')+'">'+(q.hit?'✓':'✗')+'</td></tr>';
    });
    h+='</table><div class=sub>'+e.rows.length+' 题答对率 '+e.acc+'</div>';
    $('exout').innerHTML=h; $('exbusy').textContent='';
  }catch(err){ $('exbusy').textContent='出题失败: '+err.message; }
  btn.disabled=false;
};
$('as').onclick=async()=>{
  const btn=$('as'); if(btn.disabled)return;
  btn.disabled=true;
  $('asbusy').textContent='教练在看(约 10 秒)…';
  try{
    const a=await fetch('/api/assess').then(async x=>{
      if(!x.ok){let m='HTTP '+x.status;try{m=(await x.json()).error||m}catch(_){}throw new Error(m)}
      return x.json();});
    $('asout').innerHTML='<pre style="white-space:pre-wrap">'+a.text.replace(/&/g,'&amp;').replace(/</g,'&lt;')+'</pre>';
    $('asbusy').textContent='';
  }catch(err){ $('asbusy').textContent='评估失败: '+err.message; }
  btn.disabled=false;
};
</script></body></html>"""


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _json(self, obj, code=200):
        b = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        p = self.path.split("?", 1)[0]
        if p == "/":
            b = PAGE.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(b)
        elif p == "/api/state":
            self._json(get_state())
        elif p == "/api/test":
            from urllib.parse import parse_qs
            q = parse_qs(self.path.split("?", 1)[1])
            try:
                seed = int(q.get("seed", ["34"])[0])
            except ValueError:
                self._json({"error": "seed 需为整数"}, 400)
                return
            if not _test_lock.acquire(blocking=False):
                self._json({"error": "上一个测试还在跑, 稍等再点"}, 409)
                return
            try:
                self._json(run_test(seed))
            except Exception as e:
                self._json({"error": str(e)}, 500)
            finally:
                _test_lock.release()
        elif p == "/api/dialogue":
            from urllib.parse import parse_qs
            q = parse_qs(self.path.split("?", 1)[1])
            try:
                n = int(q.get("n", ["8"])[0])
            except ValueError:
                self._json({"error": "n 需为整数"}, 400)
                return
            n = min(max(n, 1), 8)
            if not _test_lock.acquire(blocking=False):
                self._json({"error": "开考或提问进行中"}, 409)
                return
            try:
                self._json(run_dialogue(n))
            except Exception as e:
                self._json({"error": str(e)}, 500)
            finally:
                _test_lock.release()
        elif p in ("/api/exam", "/api/assess"):
            from urllib.parse import parse_qs
            q = parse_qs(self.path.split("?", 1)[1] if "?" in self.path else "")
            if p == "/api/exam":
                try:
                    n = min(max(int(q.get("n", ["8"])[0]), 1), 8)
                except ValueError:
                    self._json({"error": "n 需为整数"}, 400)
                    return
            if not _test_lock.acquire(blocking=False):
                self._json({"error": "教练忙"}, 409)
                return
            try:
                self._json(run_exam(n) if p == "/api/exam" else run_assess())
            except Exception as e:
                self._json({"error": str(e)}, 500)
            finally:
                _test_lock.release()
        else:
            self.send_error(404)


if __name__ == "__main__":
    print("si 面板: http://localhost:%d (进化循环不受影响)" % PORT)
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
