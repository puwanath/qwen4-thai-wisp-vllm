"""Solid-colour images and simple colour questions, sampled. usage: color_test.py BASE_URL MODEL TAG"""
import base64, struct, zlib
import sys,json,math,random,urllib.request,collections
from concurrent.futures import ThreadPoolExecutor
def png(c, n=224):
    raw = b"".join(b"\0" + bytes(c) * n for _ in range(n)); k = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    return "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\n" + k(b"IHDR", struct.pack(">IIBBBBB", n, n, 8, 2, 0, 0, 0)) + k(b"IDAT", zlib.compress(raw)) + k(b"IEND", b"")).decode()
U,M,tag=sys.argv[1:4]
def go(c,q,**k):
    m=[{"role":"user","content":[{"type":"image_url","image_url":{"url":png(c)}},{"type":"text","text":q}]}] if c else [{"role":"user","content":q}]
    b=dict(model=M,max_tokens=40,chat_template_kwargs={"enable_thinking":False},messages=m)
    b.update(k)
    return json.load(urllib.request.urlopen(urllib.request.Request(U+"/v1/chat/completions",json.dumps(b).encode(),{"Content-Type":"application/json"}),timeout=300))["choices"][0]
TH="ภาพนี้เป็นสีอะไร ตอบสั้นๆ"; S=dict(temperature=.7,top_p=.8,top_k=20)
R=random.Random(9); j=lambda a:max(0,min(255,a+R.randint(-15,15)))
for nm,c,w in (("red",(225,15,15),"แดง"),("green",(20,160,40),"เขียว"),("blue",(20,40,220),"น้ำเงิน"),("yellow",(240,220,20),"เหลือง"),("purple",(130,30,180),"ม่วง"),("orange",(250,130,10),"ส้ม")):
    cs=[tuple(map(j,c)) for _ in range(200)]
    with ThreadPoolExecutor(8) as ex: A=[x["message"]["content"].strip()[:24] for x in ex.map(lambda x:go(x,TH,**S),cs)]
    print(tag,nm,f"{sum(w in a for a in A)}/200",collections.Counter(a for a in A if w not in a).most_common(6))
T=[("ธงชาติไทยแถบนอกสุดสีอะไร ตอบสั้นๆ","แดง"),("เลือดมีสีอะไร ตอบสั้นๆ","แดง"),("ไฟจราจรที่ให้หยุดสีอะไร ตอบสั้นๆ","แดง"),("ใบไม้ปกติสีอะไร ตอบสั้นๆ","เขียว")]
for q,w in T:
    with ThreadPoolExecutor(8) as ex: A=[x["message"]["content"].strip()[:24] for x in ex.map(lambda _:go(None,q,**S),range(60))]
    print(tag,"text",q[:22],f"{sum(w in a for a in A)}/60",collections.Counter(a for a in A if w not in a).most_common(3))
