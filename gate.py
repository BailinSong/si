"""L4 自动合入闸门(地基,不可被进化产物修改)。
协议:patch.json = {"desc": str, "edits": [{"file": 相对路径, "old": str, "new": str}]}
全绿才合入:静态危险检查 → 应用编辑 → 沙箱内跑回归(tests/test_fixed.py)与快速自检(demo.py --quick)
→ git commit;任一环节失败自动回滚(要求合入前工作树必须干净)。
合入前工作树检查 + 失败回滚 = 闸门的最后防线。"""
import ast
import json
import os
import resource
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = os.path.join(ROOT, ".venv", "bin", "python")
FIXED = {"gate.py", "core/evaluator.py", "tests/test_fixed.py", "PLAN.md"}
BANNED = ["socket", "ctypes", "shutil", "os.system", "pickle.load",
          "__import__", "git push", "subprocess.", "requests.", "http.client"]
MAX_EDIT_BYTES = 50 * 1024


def load_patch(path):
    with open(path) as f:
        p = json.load(f)
    assert isinstance(p.get("desc"), str) and isinstance(p.get("edits"), list)
    return p


def static_ok(edits):
    for e in edits:
        rel = e["file"].replace("\\", "/")
        if rel in FIXED or any(rel.startswith(x + "/") for x in ("gate.py", "core/evaluator.py",
                                                                 "tests/", "PLAN.md")):
            return False, "触碰固定文件: " + rel
        if ".." in rel.split("/"):
            return False, "非法路径: " + rel
        new = e.get("new", "")
        if len((e.get("old", "") + new).encode()) > MAX_EDIT_BYTES:
            return False, "编辑超量"
        try:
            tree = ast.parse(new if new.strip() else "")
        except SyntaxError as ex:
            return False, "语法错误: " + rel + " @ " + str(ex.msg)[:80]
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    for bad in BANNED:
                        if a.name.startswith(bad) or bad in a.name:
                            return False, "危险导入 %s in %s" % (a.name, rel)
            if isinstance(node, ast.ImportFrom) and node.module:
                for bad in BANNED:
                    if node.module.startswith(bad):
                        return False, "危险导入 from %s in %s" % (node.module, rel)
        for bad in BANNED:
            if bad in new:
                return False, "危险字样 " + bad + " in " + rel
    return True, ""


def apply_edits(edits):
    for e in edits:
        p = os.path.join(ROOT, e["file"])
        src = open(p).read() if os.path.exists(p) else ""
        assert src.count(e["old"]) == 1, "old 串必须唯一命中: " + e["file"]
        open(p, "w").write(src.replace(e["old"], e["new"], 1))


def sandbox(cmd, timeout=900):
    def _limit():
        import resource as _r
        for attr, val in (("RLIMIT_CPU", (600, 600)),
                          ("RLIMIT_AS", (int(1.5e9), int(1.5e9))),
                          ("RLIMIT_NPROC", (256, 256))):
            try:
                _r.setrlimit(getattr(_r, attr), val)
            except (ValueError, OSError):
                pass  # macOS 个别限制不支持:保留能设的,不硬来
    r = subprocess.run([PY, "-I"] + cmd, cwd=ROOT, timeout=timeout,
                       preexec_fn=_limit, capture_output=True, text=True)
    return r.returncode, r.stdout[-2000:] + r.stderr[-2000:]


def clean_tree():
    r = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT,
                       capture_output=True, text=True)
    return r.stdout.strip() == ""


def commit(msg):
    subprocess.run(["git", "add", "-A"], cwd=ROOT, check=True)
    subprocess.run(["git", "commit", "-q", "-m", msg], cwd=ROOT, check=True)


def run(patch_path, dry=False):
    p = load_patch(patch_path)
    ok, why = static_ok(p["edits"])
    if not ok:
        print("GATE REJECT:", why)
        return 1
    if not clean_tree():
        print("GATE HOLD: 工作树不干净,先提交或回滚,再试")
        return 2
    if dry:
        print("GATE DRY OK:", p["desc"])
        return 0
    try:
        apply_edits(p["edits"])
        for script, label in (("tests/test_fixed.py", "回归"),
                              ("tests/test_terms.py", "项库回归"),
                              ("demo.py --quick --no-regress", "快速自检")):
            args = script.split()
            rc, log = sandbox(args)
            if rc != 0:
                subprocess.run(["git", "checkout", "--", "."], cwd=ROOT)
                print("GATE REVERT(%s 失败):\n%s" % (label, log))
                return 3
    except Exception as e:
        subprocess.run(["git", "checkout", "--", "."], cwd=ROOT)
        print("GATE REVERT(异常: %r)" % e)
        return 5
    commit("L4 auto-merge: " + p["desc"][:80])
    print("GATE MERGED: " + p["desc"][:80])
    return 0


if __name__ == "__main__":
    args = sys.argv[1:]
    dry = "--dry" in args
    run([a for a in args if a != "--dry"][0], dry=dry)
