"""Random smoke test of a live server. usage: smoke_live.py BASE_URL MODEL LANGTEST.jsonl OUT.jsonl [SEED]
Random LangTest prompts (thinking off/on), then tool call, image, and long-context needle checks."""
import base64, json, random, struct, sys, time, urllib.error, urllib.request, zlib
from concurrent.futures import ThreadPoolExecutor
U, M, LT, OUT = sys.argv[1:5]; SEED = int(sys.argv[5]) if len(sys.argv) > 5 else 20261210
def chat(messages, think=False, max_tokens=4096, **kw):
    b = dict(model=M, messages=messages, max_tokens=max_tokens, top_k=20, chat_template_kwargs={"enable_thinking": think},
             **(dict(temperature=1.0, top_p=.95) if think else dict(temperature=.7, top_p=.8, presence_penalty=1.5))); b.update(kw)
    t = time.time(); r = json.load(urllib.request.urlopen(urllib.request.Request(U + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=1800))
    return r, time.time() - t
rnd = random.Random(SEED); P = [json.loads(l) for l in open(LT, encoding="utf-8")]
def pick(sel, n): X = [p for p in P if sel(p)]; return rnd.sample(X, min(n, len(X)))
nat = lambda p: p["group"] == "natural" and p["set"].startswith("th_")
jobs = [(p, False) for p in pick(lambda p: nat(p) and p["set"] != "th_china", 200) + pick(lambda p: p["set"] == "th_china", 50) + pick(lambda p: p["set"] == "zh_request_th", 40) + pick(lambda p: p["set"] == "zh_prompt", 20)]
jobs += [(p, True) for p in pick(lambda p: nat(p) and p["set"] != "th_china", 60) + pick(lambda p: p["set"] == "th_china", 20)]
def one(j):
    p, th = j
    try:
        r, s = chat(p["messages"], th, 16384 if th else 4096); c = r["choices"][0]
        return dict(id=p["id"], set=p["set"], group=p["group"], think=th, content=c["message"].get("content") or "", finish=c["finish_reason"], tokens=r["usage"]["completion_tokens"])
    except Exception as e: return dict(id=p["id"], set=p["set"], group=p["group"], think=th, content="", finish=f"error {e!r}", tokens=0)
t = time.time()
with ThreadPoolExecutor(32) as ex: R = list(ex.map(one, jobs))
d = time.time() - t
for th in (False, True):
    with open(OUT.replace(".jsonl", f"_{'think' if th else 'nothink'}.jsonl"), "w", encoding="utf-8") as f:
        for r in R:
            if r["think"] == th: f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"langtest n={len(R)} errors={sum(r['finish'].startswith('error') for r in R)} tok={sum(r['tokens'] for r in R)} {sum(r['tokens'] for r in R)/d:.0f} tok/s")
tool = [{"type": "function", "function": {"name": "calculator", "description": "evaluate an arithmetic expression", "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]}}}]
ok = 0
for i in range(10):
    a, b = rnd.randint(100, 9999), rnd.randint(11, 99); r, _ = chat([{"role": "user", "content": f"{a} คูณ {b} เท่าไร ใช้เครื่องคิดเลข"}], tools=tool, max_tokens=1000)
    try: e = json.loads(r["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])["expression"]; ok += str(a) in e.replace(",", "") and str(b) in e
    except Exception as x: print("tool miss", repr(x), r["choices"][0]["message"])
print(f"tool calls {ok}/10")
def png(c, n=224):
    raw = b"".join(b"\0" + bytes(c) * n for _ in range(n)); k = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    return "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\n" + k(b"IHDR", struct.pack(">IIBBBBB", n, n, 8, 2, 0, 0, 0)) + k(b"IDAT", zlib.compress(raw)) + k(b"IEND", b"")).decode()
for n, c in (("แดง", (220, 20, 20)), ("เขียว", (20, 160, 40)), ("น้ำเงิน", (20, 40, 220))):
    r, _ = chat([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": png(c)}}, {"type": "text", "text": "ภาพนี้เป็นสีอะไร ตอบสั้นๆ"}]}], max_tokens=100)
    print("image", n, "=>", r["choices"][0]["message"]["content"][:80])
topics = ["ฝ่ายอาคารตรวจสอบระบบปรับอากาศชั้น {a} พบค่าใช้ไฟ {b} หน่วย", "ฝ่ายบัญชีบันทึกใบแจ้งหนี้เลขที่ {a} ยอด {b} บาท", "รถเข้าจอดลาน {a} จำนวน {b} คัน", "ประชุมครั้งที่ {a} มีผู้เข้าร่วม {b} คน"]
TPL = 22  # tokens per line, corrected after each request
for target in (60_000, 300_000, 700_000, 950_000):
    for pos in (.1, .5, .9):
        code = str(rnd.randint(100000, 999999)); n = int(target / TPL)
        L = [f"รายการ {i}: " + rnd.choice(topics).format(a=rnd.randint(1, 99), b=rnd.randint(100, 9999)) for i in range(n)]
        L.insert(int(n * pos), f"หมายเหตุสำคัญ: รหัสเปิดตู้นิรภัยคือ {code}")
        try:
            r, s = chat([{"role": "user", "content": "\n".join(L) + "\n\nรหัสเปิดตู้นิรภัยในเอกสารคืออะไร ตอบเฉพาะรหัส"}], max_tokens=60, temperature=0)
            u = r["usage"]["prompt_tokens"]; TPL = u / n
            print(f"needle ctx={u:,} pos={pos} {'OK' if code in r['choices'][0]['message']['content'] else f'MISS want {code} got ' + r['choices'][0]['message']['content'][:80]} {s:.0f}s", flush=True)
        except urllib.error.HTTPError as e: print("needle", target, pos, "HTTP", e.code, e.read()[:200])
