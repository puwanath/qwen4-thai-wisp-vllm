"""Thai article generation speed at 1, 8 and 32 concurrent requests (streamed, up to 800 tokens each). usage: speed.py BASE_URL MODEL"""
import json, random, statistics as st, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
URL, MODEL = sys.argv[1:3]
TOPICS = ["การจัดการขยะในเมือง", "ประวัติศาสตร์อยุธยา", "การดูแลสุขภาพผู้สูงอายุ", "พลังงานแสงอาทิตย์", "การท่องเที่ยวชุมชน", "การวางแผนการเงิน", "เกษตรอินทรีย์", "ความปลอดภัยไซเบอร์"]
def one(job):
    i, think = job   # the random prefix defeats prefix caching
    b = {"model": MODEL, "messages": [{"role": "user", "content": f"[{random.random()}] เขียนบทความภาษาไทยอย่างละเอียดเรื่อง{TOPICS[i % 8]}"}], "max_tokens": 800,
         "temperature": .7, "stream": True, "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": think}}
    t = time.time(); first = None; n = 0
    for l in urllib.request.urlopen(urllib.request.Request(URL + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=300):
        l = l.decode().strip()
        if not l.startswith("data: ") or l == "data: [DONE]": continue
        d = json.loads(l[6:])
        if d.get("usage"): n = d["usage"]["completion_tokens"]
        if first is None and d.get("choices"):
            x = d["choices"][0]["delta"]
            if x.get("content") or x.get("reasoning") or x.get("reasoning_content"): first = time.time()
    e = time.time(); return first - t, (n - 1) / (e - first), n
one((0, False))
for think in (False, True):
    for c, n in ((1, 5), (8, 24), (32, 96)):
        t = time.time()
        with ThreadPoolExecutor(c) as ex: R = list(ex.map(one, [(i, think) for i in range(n)]))
        w = time.time() - t
        print(f"thinking={'on' if think else 'off'} concurrency={c} requests={n} ttft_ms={1000 * st.median(r[0] for r in R):.0f} per_request={st.median(r[1] for r in R):.0f} total={sum(r[2] for r in R) / w:.0f} tok/s", flush=True)
