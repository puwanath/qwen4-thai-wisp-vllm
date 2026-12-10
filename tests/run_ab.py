"""Run a fixed subset of OpenThai-LangTest-v1 (langtest_v1.jsonl in the current folder); writes out/ARM_mask0_MODE.jsonl.
usage: run_ab.py BASE_URL MODEL ARM MODE(nothink|think)"""
import concurrent.futures as cf, json, os, sys, time, urllib.request
URL, MODEL, arm, mode = sys.argv[1:5]; os.makedirs("out", exist_ok=True)
TAKE = {"nothink": {"th_instruct": 400, "th_chat": 200, "th_general": 150, "th_code": 75, "th_math": 40, "th_long": 50, "th_china": 140,
                    "en_instruct": 150, "en_china": 60, "zh_request_th": 120, "zh_prompt": 60},
        "think": {"th_instruct": 100, "th_chat": 60, "th_general": 50, "th_china": 40, "zh_request_th": 40}}[mode]
S = {"nothink": dict(temperature=.7, top_p=.8, top_k=20, presence_penalty=1.5, max_tokens=3072, chat_template_kwargs={"enable_thinking": False}),
     "think": dict(temperature=1., top_p=.95, top_k=20, presence_penalty=0., max_tokens=12288)}[mode]
jobs, n = [], {}
for l in open("langtest_v1.jsonl", encoding="utf-8"):
    r = json.loads(l); k = n.get(r["set"], 0)
    if k < TAKE.get(r["set"], 0): n[r["set"]] = k + 1; jobs.append(r)
def go(r):
    b = {"model": MODEL, "messages": r["messages"], "seed": 7, **S}
    try:
        q = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"})
        d = json.load(urllib.request.urlopen(q, timeout=1500)); c = d["choices"][0]; m = c["message"]
        return dict(id=r["id"], set=r["set"], group=r["group"], content=m.get("content") or "", reasoning=m.get("reasoning") or m.get("reasoning_content") or "", finish=c["finish_reason"], tokens=d["usage"]["completion_tokens"])
    except Exception as e: return dict(id=r["id"], set=r["set"], group=r["group"], content="", reasoning="", finish="error:" + repr(e)[:200], tokens=0)
t = time.time()
with cf.ThreadPoolExecutor(48) as ex: out = list(ex.map(go, jobs))
dt = time.time() - t
with open(f"out/{arm}_mask0_{mode}.jsonl", "w", encoding="utf-8") as f:
    for r in out: f.write(json.dumps(r, ensure_ascii=False) + "\n")
tok = sum(r["tokens"] for r in out); err = [r["finish"] for r in out if r["finish"].startswith("error")]
print(f"{arm} {mode}: n={len(out)} errors={len(err)} {err[:1]} tokens={tok} {dt:.0f}s {tok/dt:.0f} tok/s", flush=True)
