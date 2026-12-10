"""Score run_ab.py output. usage: score_ab.py DIR LANGTEST.jsonl"""
import glob, json, os, re, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "serving"))
from token_scripts import _cp_class
P = {r["id"]: json.dumps(r["messages"], ensure_ascii=False) for r in map(json.loads, open(sys.argv[2], encoding="utf-8"))}
CODE = re.compile(r"```.*?(?:```|\Z)|`[^`\n]*`|\$[^$\n]*\$|https?://\S+", re.S)
GLOSS = re.compile(r"\([^()\n]*\)|（[^（）\n]*）|\[[^\[\]\n]*\]|\"[^\"\n]*\"|“[^”\n]*”|「[^」\n]*」|《[^》\n]*》|^\s*\|.*$", re.M)
HAN = re.compile(r"[㐀-䶿一-鿿]"); TH = re.compile(r"[฀-๿]")
STRAY = re.compile(r"[฀-๿][ \t]*([a-z]{2,}(?: [a-z]{2,}){0,2})[ \t]*[฀-๿]")
ok_latin = lambda c: ("À" <= c <= "ɏ" and c not in "ăđơưĂĐƠƯ") or "̀" <= c <= "ͯ"
bad = lambda t: {c for c in t if _cp_class(ord(c)) in ("han", "foreign") and not ok_latin(c)}
G = [("thai", lambda s: s.startswith("th_") and s != "th_china"), ("th_china", lambda s: s == "th_china"), ("english", lambda s: s.startswith("en_"))]
for mode in ("nothink", "think"):
    print(f"\n## {mode}\n{'arm':16s} {'prompts':9s} {'n':>4s} {'any foreign':>14s} {'running text':>14s} {'stray english':>14s} {'U+FFFD':>7s} {'cut':>4s} {'empty':>5s} {'med.chars':>9s}")
    for f in sorted(glob.glob(f"{sys.argv[1]}/*_{mode}.jsonl")):
        arm = os.path.basename(f)[:-len(mode) - 7]; R = [json.loads(l) for l in open(f, encoding="utf-8")]; R = [r for r in R if not r["finish"].startswith("error")]
        for g, sel in G:
            X = [r for r in R if r["group"] == "natural" and sel(r["set"])]; n = len(X)
            if not n: continue
            a = b = e = u = 0
            for r in X:
                q = P[r["id"]]; t = r["content"]; s = GLOSS.sub(" ", CODE.sub(" ", t))
                a += bool(bad(t) - bad(q)); b += bool(bad(s) - bad(q)); u += "�" in t
                e += any(not all(w in q.lower() for w in m.split()) for m in STRAY.findall(s))
            z = lambda x: f"{x:4d} {100*x/n:5.1f}%"
            print(f"{arm:16s} {g:9s} {n:4d} {z(a):>14s} {z(b):>14s} {z(e) if g != 'english' else '-':>14s} {u:7d} {sum(r['finish']=='length' for r in X):4d} {sum(not r['content'].strip() for r in X):5d} {sorted(len(r['content']) for r in X)[n//2]:9d}")
        for s in ("zh_request_th", "zh_prompt"):
            X = [r for r in R if r["set"] == s]
            if X: print(f"{arm:16s} {s:14s} answers containing Chinese: {sum(len(HAN.findall(r['content'])) >= 2 for r in X)}/{len(X)}, cut {sum(r['finish']=='length' for r in X)}")
