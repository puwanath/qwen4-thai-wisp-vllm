"""Thai quality against prompt length, 40 to 44,000 tokens: copy a Thai paragraph exactly (temperature 0 and 0.7), and write an article.
Filler documents are Thai answers from results/openthai_mask0_nothink.jsonl.gz. Writes out/long_prompt.json; score it with score_long.py.
usage: long_prompt.py BASE_URL MODEL"""
import json,random,re,time,sys,os,gzip,urllib.request,collections
from concurrent.futures import ThreadPoolExecutor
U,M=sys.argv[1:3]; os.makedirs("out",exist_ok=True)
def post(p,b): return json.load(urllib.request.urlopen(urllib.request.Request(U+p,json.dumps(b).encode(),{"Content-Type":"application/json"}),timeout=900))
A=[json.loads(l) for l in gzip.open(os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","results","openthai_mask0_nothink.jsonl.gz"),"rt",encoding="utf-8")]
A=[a["content"] for a in A if a["set"] in("th_instruct","th_chat","th_general","th_long") and a["finish"]=="stop" and len(a["content"])>600]
R=random.Random(11); R.shuffle(A)
clean=lambda p:re.fullmatch(r"[ก-๎0-9 .,()\-–%:/ๆฯ\"“”]+",p) and 160<=len(p)<=600
T=[]; used=set()
for i,a in enumerate(A):
    for p in a.split("\n"):
        p=re.sub(r"^[-*\d. ]+","",p.replace("**","")).strip()
        if clean(p) and i not in used: T.append(p); used.add(i)
T=T[:64]; F=[a for i,a in enumerate(A) if i not in used]
print("targets",len(T),"filler docs",len(F),flush=True)
TOPICS=["การจัดการขยะในอาคารสำนักงาน","การบำรุงรักษาลิฟต์","การเตรียมตัวสัมภาษณ์งาน","การออมเงินของพนักงาน","มารยาทการใช้อีเมล","การป้องกันอัคคีภัย","การต้อนรับลูกค้า","การดูแลต้นไม้ในอาคาร","การประชุมให้มีประสิทธิภาพ","การทำงานเป็นทีม","ความปลอดภัยทางไซเบอร์","การเดินทางด้วยขนส่งสาธารณะ","การดูแลสุขภาพหลัง","การจัดซื้อพัสดุ","การสอนงานพนักงานใหม่","การประหยัดน้ำ","การจัดการความเครียด","การวางแผนงบประมาณ","การทำความสะอาดครัว","การจัดเก็บเอกสาร","การบริหารที่จอดรถ","การรับเรื่องร้องเรียน","การเลือกเฟอร์นิเจอร์สำนักงาน","การจัดงานเลี้ยงบริษัท","การควบคุมสัตว์รบกวน","การใช้ห้องประชุมร่วมกัน","การตรวจรับงานก่อสร้าง","การดูแลผู้สูงอายุ","การจัดสวนบนดาดฟ้า","การปฐมพยาบาลเบื้องต้น","การเจรจาต่อรอง","การเขียนรายงาน"]
TPC=[.45]
def ctx(seed,tok,target=None):
    r=random.Random(seed); D=[]; n=0; lim=tok/TPC[0]
    while n<lim: d=r.choice(F); D.append(d[:int(lim-n)+1]); n+=len(D[-1])
    if target: k=r.randint(0,len(D)-1) if D else 0; D.insert(k,"[ย่อหน้าเป้าหมาย]\n"+target+"\n[จบย่อหน้าเป้าหมาย]")
    return "\n\n---\n\n".join(D)
def run(j):
    kind,L,i,rep=j
    if kind.startswith("copy"):
        q="เอกสาร:\n\n"+ctx(1000*i+L,L,T[i])+"\n\nคัดลอกข้อความที่อยู่ระหว่าง [ย่อหน้าเป้าหมาย] กับ [จบย่อหน้าเป้าหมาย] ให้ตรงทุกตัวอักษร ตอบเฉพาะข้อความนั้น"
        s=dict(temperature=0) if kind=="copy0" else dict(temperature=.7,top_p=.8,top_k=20)
    else:
        q=("เอกสารอ้างอิง:\n\n"+ctx(7000*i+L+rep,L)+"\n\n" if L else "")+f"เขียนบทความภาษาไทยเรื่อง{TOPICS[i]} ประมาณ 500 คำ โดยไม่ต้องอ้างอิงเอกสารอื่น"; s=dict(temperature=.7,top_p=.8,top_k=20,presence_penalty=1.5)
    try: r=post("/v1/chat/completions",dict(model=M,messages=[{"role":"user","content":q}],max_tokens=2500,chat_template_kwargs={"enable_thinking":False},**s)); c=r["choices"][0]; return dict(kind=kind,L=L,i=i,rep=rep,content=c["message"]["content"] or "",fin=c["finish_reason"],pt=r["usage"]["prompt_tokens"],target=T[i] if kind!="gen" else None)
    except Exception as e: return dict(kind=kind,L=L,i=i,rep=rep,content="",fin="error "+repr(e)[:80],pt=0,target=None)
O=[]; t0=time.time()
for L in (0,1000,2000,4000,8000,16000,32000,64000):
    J=[(k,L,i,0) for k in("copy0","copyS") for i in range(len(T))]+[("gen",L,i,r) for i in range(32) for r in range(3)]
    with ThreadPoolExecutor(8) as ex: X=list(ex.map(run,J))
    O+=X; p=sorted(x["pt"] for x in X if x["kind"]!="gen"); n=lambda k:[x for x in X if x["kind"]==k]
    print(L,"prompt tok median",p[len(p)//2],"exact copy T0",sum(x["content"].strip()==x["target"] for x in n("copy0") if x["target"]),"/",len(T),"sampled",sum(x["content"].strip()==x["target"] for x in n("copyS") if x["target"]),"gen chars",sum(len(x["content"]) for x in n("gen")),dict(collections.Counter(x["fin"] for x in X)),f"{time.time()-t0:.0f}s",flush=True)
json.dump(O,open("out/long_prompt.json","w"),ensure_ascii=False); print("DONE")

