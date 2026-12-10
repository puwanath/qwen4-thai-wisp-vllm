"""Compare two server settings (here MTP 3 and MTP 0): Thai exam, short facts, solid-colour images, Thai answers, speed.
Run once per setting; writes out/mtpab_TAG.json. Needs langtest_v1.jsonl in the current folder and a copy of typhoon-ai/thai_exam:
  hf download typhoon-ai/thai_exam --repo-type dataset --include "data/*" --local-dir thai_exam
usage: mtp_compare.py BASE_URL MODEL TAG"""
import os
HERE=os.path.dirname(os.path.abspath(__file__)); os.makedirs("out",exist_ok=True)
import sys,json,random,re,time,urllib.request,collections
from concurrent.futures import ThreadPoolExecutor
src=open(os.path.join(HERE,'color_test.py'),encoding='utf-8').read(); ns={}; exec("import struct,zlib,base64\n"+src[src.index("def png"):src.index("U,M,tag")],ns); png=ns['png']
U,M,tag=sys.argv[1:4]; NT=dict(temperature=.7,top_p=.8,top_k=20,presence_penalty=1.5,chat_template_kwargs={"enable_thinking":False}); TH=dict(temperature=1.,top_p=.95,top_k=20)
def call(m,**k):
    b=dict(model=M,messages=m if isinstance(m,list) else [{"role":"user","content":m}],**k)
    for a in range(2):
        try: return json.load(urllib.request.urlopen(urllib.request.Request(U+"/v1/chat/completions",json.dumps(b).encode(),{"Content-Type":"application/json"}),timeout=1200))
        except Exception as e: err=repr(e)
    return {"choices":[{"message":{"content":""},"finish_reason":"error "+err}],"usage":{"completion_tokens":0}}
def pm(f,X,w=32):
    with ThreadPoolExecutor(w) as ex: return list(ex.map(f,X))
out={}; E=[json.loads(l) for c in ('a_level','ic','onet','tgat','tpat1') for l in open(f'thai_exam/data/{c}/{c}_test.jsonl',encoding='utf-8') if l.strip()]; t0=time.time()
def ex(q): return q["question"]+"\n"+"\n".join(f"{k}. {q[k]}" for k in "abcde" if q.get(k))+"\n\nตอบเฉพาะตัวอักษรของตัวเลือกที่ถูกเพียงตัวเดียว (a, b, c, d หรือ e)"
def pick(s): m=re.search(r"\b([a-eA-E])\b",s or ""); return m[1].lower() if m else None
def run(name,qs,reps,**k):
    J=[(i,r) for i in qs for r in range(reps)]; A=pm(lambda j:call(ex(E[j[0]]),**k),J)
    R=[dict(i=j[0],r=j[1],p=pick(a["choices"][0]["message"].get("content")),ok=pick(a["choices"][0]["message"].get("content"))==str(E[j[0]]["answer"]).lower(),fin=a["choices"][0]["finish_reason"],tok=a["usage"]["completion_tokens"]) for j,a in zip(J,A)]
    out[name]=R; print(f"{tag} {name}: {sum(r['ok'] for r in R)}/{len(R)} = {100*sum(r['ok'] for r in R)/len(R):.1f}% noparse={sum(r['p'] is None for r in R)} fin={dict(collections.Counter(r['fin'] for r in R))} {time.time()-t0:.0f}s",flush=True)
run("exam_sampled",range(len(E)),4,max_tokens=20,**NT)
run("exam_greedy",range(len(E)),1,max_tokens=20,temperature=0,chat_template_kwargs={"enable_thinking":False})
run("exam_think",random.Random(3).sample(range(len(E)),200),1,max_tokens=12288,**TH)
P=dict(NT); P.pop("presence_penalty")
for q,w in (("ธงชาติไทยแถบนอกสุดสีอะไร ตอบสั้นๆ","แดง"),("ดาวเคราะห์ที่ใหญ่ที่สุดในระบบสุริยะคืออะไร ตอบสั้นๆ","พฤหัส"),("เมืองหลวงของออสเตรเลียคือเมืองอะไร ตอบสั้นๆ","แคนเบอร์รา"),("ปี พ.ศ. 2569 ตรงกับ ค.ศ. อะไร ตอบสั้นๆ","2026"),("17 คูณ 24 เท่ากับเท่าไร ตอบสั้นๆ","408")):
    A=[a["choices"][0]["message"]["content"] for a in pm(lambda _:call(q,max_tokens=40,**P),range(200),8)]; out["fact "+q]=A
    print(tag,"fact",q[:34],f"{sum(w in a for a in A)}/200",collections.Counter(a.strip()[:24] for a in A if w not in a).most_common(3),flush=True)
R=random.Random(9); j=lambda a:max(0,min(255,a+R.randint(-15,15)))
for n,c,w in (("red",(225,15,15),"แดง"),("blue",(20,40,220),"น้ำเงิน")):
    A=[a["choices"][0]["message"]["content"] for a in pm(lambda c:call([{"role":"user","content":[{"type":"image_url","image_url":{"url":png(c)}},{"type":"text","text":"ภาพนี้เป็นสีอะไร ตอบสั้นๆ"}]}],max_tokens=40,**P),[tuple(map(j,c)) for _ in range(200)],8)]; out["img "+n]=A
    print(tag,"image",n,f"{sum(w in a for a in A)}/200",flush=True)
L=[json.loads(l) for l in open('langtest_v1.jsonl',encoding='utf-8')]; L=random.Random(41).sample([p for p in L if p["group"]=="natural" and p["set"] in("th_instruct","th_chat","th_general")],300)
out["lang"]=[dict(id=p["id"],set=p["set"],group=p["group"],content=a["choices"][0]["message"]["content"] or "",finish=a["choices"][0]["finish_reason"],tokens=a["usage"]["completion_tokens"]) for p,a in zip(L,pm(lambda p:call(p["messages"],max_tokens=4096,**NT),L))]
print(tag,"lang",collections.Counter(r["finish"] for r in out["lang"]),f"{time.time()-t0:.0f}s",flush=True)
for w,n in ((1,6),(8,32),(32,128)):
    def g(i):
        t=time.time(); r=call(f"ชุดที่ {i}-{w}: เขียนบทความภาษาไทยเรื่องการประหยัดพลังงานในอาคารสำนักงาน ความยาวประมาณ 600 คำ",max_tokens=800,**NT); return r["usage"]["completion_tokens"],time.time()-t
    t=time.time(); A=pm(g,range(n),w); out[f"speed{w}"]=[sum(a/b for a,b in A)/n,sum(a for a,_ in A)/(time.time()-t)]; print(tag,f"speed c={w} per-request={out[f'speed{w}'][0]:.0f} total={out[f'speed{w}'][1]:.0f} tok/s",flush=True)
json.dump(out,open(f"out/mtpab_{tag}.json","w"),ensure_ascii=False); print(tag,"DONE",f"{time.time()-t0:.0f}s")

