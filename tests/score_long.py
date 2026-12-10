"""Score long_prompt.py output and count repetition loops in the A/B answers. Needs pythainlp.
usage: score_long.py long_prompt.json[.gz] [AB_ANSWERS.jsonl.gz ...]"""
import collections, gzip, json, re, sys
from pythainlp.corpus import thai_words
from pythainlp.tokenize import word_tokenize
read = lambda f: (gzip.open if f.endswith(".gz") else open)(f, "rt", encoding="utf-8").read()
W = set(thai_words()); TH = re.compile("[ก-๎]+"); REP = re.compile(r"(.{2,12}?)\1{14,}", re.S)
oov = lambda t: sum(len(w) > 2 and w not in W for s in TH.findall(t) for w in word_tokenize(s, engine="newmm"))
chars = lambda t: sum(map(len, TH.findall(t)))
def loop(t):
    """a 2-12 character unit repeated 15+ times (not a table rule), or 25+ numbered symbols such as @[1]@[2]"""
    return any(re.search(r"[^\s\-=_.|*─━═:~#·•]", m[1]) for m in REP.finditer(t)) or bool(re.search(r"(?:[^\wก-๎\s]{1,4}\d{1,4}[^\wก-๎\s]{1,4}){25,}", t))
X = json.loads(read(sys.argv[1]))
print("prompt tokens (median) | exact copies | copies with a wrong Thai character | articles | out-of-dictionary words per 10k Thai chars | loops")
for L in sorted({x["L"] for x in X}):
    C = [x for x in X if x["L"] == L and x["kind"] != "gen"]; G = [x for x in X if x["L"] == L and x["kind"] == "gen"]
    exact = sum(x["content"].strip() == x["target"] for x in C); wrong = sum(x["target"] not in x["content"] for x in C)
    ok = [x["content"] for x in G if chars(x["content"])]; rate = sum(1e4 * oov(t) / chars(t) for t in ok) / len(ok)
    print(f"{sorted(x['pt'] for x in C)[len(C) // 2]:6d} | {exact}/{len(C)} | {wrong}/{len(C)} | {len(G)} | {rate:.1f} | {sum(loop(x['content']) for x in G)}/{len(G)}")
for f in sys.argv[2:]:
    R = [json.loads(l) for l in read(f).splitlines()]; print(f"loops {f.split('/')[-1]}: {sum(loop(r['content']) for r in R)}/{len(R)}")
