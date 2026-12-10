# ลดภาษาต่างประเทศหลุดในคำตอบไทยของ Qwen4-35B-A3B-FP8 บน vLLM ด้วยแนวคิด Wisp

> **นี่คือการทดสอบส่วนตัว** ทำบนเครื่องเดียว GPU เดียว วันที่ 10 ธันวาคม 2026 ไม่ใช่ benchmark ทางการ และไม่ได้จัดทำหรือรับรองโดย Centillex, 9meo, iApp, Qwen หรือ vLLM ควรทดสอบกับงานของคุณเองก่อนใช้จริง

*English: a personal, single-machine test of serving Qwen4-35B-A3B-FP8 on vLLM with a Thai-repaired `lm_head`, based on Centillex's Wisp method. No fine-tuning, no adapter. Foreign-script leaks in the running text of general Thai answers went from 52.9% to 0.9% (thinking off).*

## ผลโดยย่อ

Qwen4-35B-A3B-FP8 มักมีอักษรจีนและคำอังกฤษแทรกในคำตอบไทย การแก้ `lm_head.weight` เพียง tensor เดียวลดอาการนี้ได้มากโดยไม่ต้องเทรน

| ปิดโหมดคิด | Qwen4 เดิม | Qwen4 + Wisp |
|---|---:|---:|
| ไทยทั่วไป: อักษรต่างชาติหลุดกลางข้อความ | 52.9% | **0.9%** |
| ไทยทั่วไป: คำอังกฤษแทรก | 45.2% | **4.4%** |
| ขอภาษาจีนด้วยคำถามไทย แล้วได้อักษรจีน | 120/120 | 119/120 |

## เครดิต

แนวคิดและส่วนที่แก้โมเดลเป็นผลงานของผู้พัฒนาต่อไปนี้ repo นี้เพียงนำมาประกอบ รัน และวัดผล

- **คุณชาญวิทย์ แก้วกสิ (Chanwit Kaewkasi) และ Centillex** เจ้าของ [Wisp](https://github.com/centillex-labs/wisp) และ[วิธีแก้ภาษาไทยของ Qwen4](https://github.com/centillex-labs/wisp/blob/main/docs/qwen4-thai-fix.md) เผยแพร่เป็น [Qwen4-35B-A3B-TH-GGUF](https://huggingface.co/centillex/Qwen4-35B-A3B-TH-GGUF)
- **9meo** ผู้พอร์ตวิธีนี้มาเป็น safetensors FP8 ใน [Qwen4-35B-A3B-TH-FP8](https://huggingface.co/9meo/Qwen4-35B-A3B-TH-FP8) สคริปต์ใน repo นี้ดาวน์โหลด `lm_head` ที่แก้แล้วจากที่นี่
- **iApp Technology** ผู้จัดทำชุดทดสอบ [OpenThai-LangTest-v1](https://huggingface.co/datasets/iapp/OpenThai-LangTest-v1) และโมเดล [OpenThai 2.2](https://huggingface.co/iapp/OpenThai2.2-Qwen4-35b-a3b-FP8) ที่ใช้เทียบ
- **ทีม Qwen** ผู้พัฒนา [Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) และ **ทีม [vLLM](https://github.com/vllm-project/vllm)**

## หลักการ

`W' = W + B·A` โดย `W` คือ `lm_head.weight`

- **A** ตรวจบริบทจาก hidden state สุดท้าย: กำลังเขียนร้อยแก้วไทย, ไทยแบบเว้นวงเล็บสองภาษา, และเพิ่งจบ `</think>`
- **B** คือค่าปรับราย token เช่น ลดคะแนนอักษรจีนขณะเขียนไทย

ค่าปรับแทบไม่ทำงานเมื่อเขียนจีนหรือโค้ด โมเดลจึงยังตอบภาษาจีนได้เมื่อถูกขอ ต่างจากการแบน token ทั้งหมด และไม่มีงานเพิ่มตอน inference

## วิธีใช้

ต้องมี Docker พร้อม NVIDIA Container Toolkit, Python 3 และพื้นที่ราว 40 GB

```bash
# 1. โหลดโมเดลต้นทาง (ทดสอบกับ revision นี้)
hf download Qwen/Qwen4-35B-A3B-FP8 --revision 96ea0a8503cae69ab63ba4710bce595e50d2998e --local-dir Qwen4-35B-A3B-FP8

# 2. ใส่ lm_head ที่แก้แล้ว (โหลดเพิ่ม 1 GB และตรวจ SHA-256 ให้)
python3 serving/build_th_checkpoint.py Qwen4-35B-A3B-FP8 Qwen4-35B-A3B-TH-FP8

# 3. เปิด vLLM ที่ context 1M
MODEL_DIR=$PWD/Qwen4-35B-A3B-TH-FP8 ./serving/run-vllm.sh
```

API อยู่ที่ `http://127.0.0.1:8003/v1` ชื่อโมเดล `qwen4-35b-a3b-th` ตั้งค่าอื่นผ่านตัวแปรต้นไฟล์ [`serving/run-vllm.sh`](serving/run-vllm.sh) เช่น `MAX_MODEL_LEN=262144` หรือ `MTP_TOKENS=0`

| โหมด | temperature | top_p | top_k | presence_penalty |
|---|---:|---:|---:|---:|
| ปิดคิด (`"chat_template_kwargs": {"enable_thinking": false}`) | 0.7 | 0.8 | 20 | 1.5 |
| เปิดคิด | 1.0 | 0.95 | 20 | 0 |

## เครื่องที่ใช้ทดสอบ

| รายการ | ค่า |
|---|---|
| GPU | NVIDIA RTX PRO 6000 Blackwell Max-Q 96 GB จำนวน 1 ใบ, driver 620.70.06 |
| CPU / RAM | Intel Xeon Silver 4510 / 103 GiB |
| vLLM | image `vllm/vllm-openai:qwen4`, build `0.1.dev26393+gf247de72b` (digest อยู่ใน `run-vllm.sh`) |
| ค่าที่ใช้จริง | context 1,048,576, KV cache nvfp4, `gpu-memory-utilization` 0.92, MTP 3 |
| VRAM ที่ใช้ | 88.9 GB (โมเดล 37.5 GiB, KV cache 45.8 GiB) |
| KV cache | 6.83 ล้าน token รองรับ request ขนาด 1M พร้อมกันได้ 6.5 ตามที่ vLLM รายงาน |

ความเร็วบทความไทย ปิดโหมดคิด ไม่เกิน 800 token:

| request พร้อมกัน | ต่อ request | รวม |
|---:|---:|---:|
| 1 | 149 tok/s | 149 tok/s |
| 8 | 81 tok/s | 619 tok/s |
| 32 | 47 tok/s | 1,427 tok/s |

## ผลทดสอบ

### 1. เทียบโมเดล

ใช้โจทย์จาก [OpenThai-LangTest-v1](https://huggingface.co/datasets/iapp/OpenThai-LangTest-v1) ชุดเดียวกันทุกแบบ ปิดคิด 1,445 ข้อ เปิดคิด 290 ข้อ ข้อละ 1 คำตอบ context 65,536 ไม่เปิด MTP ไม่มี request ที่ error

"แบน token" คือ logits processor ที่ตั้งคะแนน token อักษรต่างชาติ 97,178 ตัวเป็น −∞ และยกเว้นให้เมื่อผู้ใช้พิมพ์อักษรนั้นตั้งแต่ 30% ของข้อความ โค้ดส่วนนี้ไม่ได้รวมใน repo

| ปิดโหมดคิด | เดิม | เดิม + แบน token | **Wisp** | Wisp + แบน token | OpenThai 2.2 |
|---|---:|---:|---:|---:|---:|
| ไทยทั่วไป (915): หลุดกลางข้อความ | 52.9% | 1.3% | **0.9%** | 0.4% | 0.1% |
| ไทยทั่วไป: คำอังกฤษแทรก | 45.2% | 47.3% | **4.4%** | 4.7% | 1.7% |
| ไทยเรื่องจีน (140): หลุดกลางข้อความ | 93.6% | 1.4% | **0.0%** | 0.0% | 0.0% |
| ไทยเรื่องจีน: คำอังกฤษแทรก | 82.9% | 85.0% | **5.7%** | 3.6% | 4.3% |
| อังกฤษ (210): หลุดกลางข้อความ | 0.5% | 0.0% | 2.4% | 0.0% | 0.0% |
| ขอภาษาจีนด้วยคำถามไทย: ได้อักษรจีน | 120/120 | 0/120 | **119/120** | 0/120 | 114/120 |
| ถามเป็นภาษาจีน: ได้อักษรจีน | 60/60 | 60/60 | **60/60** | 60/60 | 0/60 |

| เปิดโหมดคิด | เดิม | เดิม + แบน token | **Wisp** | Wisp + แบน token | OpenThai 2.2 |
|---|---:|---:|---:|---:|---:|
| ไทยทั่วไป (210): หลุดกลางข้อความ | 81.0% | 4.8% | **2.9%** | 0.0% | 0.0% |
| ไทยทั่วไป: คำอังกฤษแทรก | 69.0% | 79.0% | **12.9%** | 11.0% | 8.1% |
| ไทยเรื่องจีน (40): หลุดกลางข้อความ | 97.5% | 17.5% | **5.0%** | 0.0% | 0.0% |
| ขอภาษาจีนด้วยคำถามไทย: ได้อักษรจีน | 40/40 | 0/40 | **40/40** | 0/40 | 28/40 |

OpenThai 2.2 หลุดน้อยที่สุด แต่เป็นโมเดลที่ fine-tune แล้ว จึงเป็นทางเลือกที่ดีถ้าไม่ได้ต้องการให้ตอบเป็นภาษาจีน

### 2. Service จริงที่ context 1M และ MTP 3

| รายการ | ผล |
|---|---:|
| ไทยทั่วไป ปิดคิด สุ่ม 200 ข้อ: หลุดกลางข้อความ | 0 |
| ไทยทั่วไป ปิดคิด: คำอังกฤษแทรก | 5 (2.5%) |
| ไทยทั่วไป เปิดคิด สุ่ม 60 ข้อ: หลุดกลางข้อความ | 1 |
| ไทยเรื่องจีน ปิดคิด 50 ข้อ / เปิดคิด 20 ข้อ: หลุดกลางข้อความ | 1 / 3 |
| ขอภาษาจีนด้วยคำถามไทย: ได้อักษรจีน | 40/40 |
| เรียก tool เครื่องคิดเลขขั้นเดียว | 10/10 |
| หารหัสที่ซ่อนในเอกสาร 20k token (ต้น กลาง ท้าย) | 12/12 |
| หารหัสที่ซ่อนในเอกสาร 60k, 300k, 700k และ 950k token (ต้น กลาง ท้าย) | 12/12 |

ที่ 950k token ใช้เวลาตอบราว 60 วินาที โจทย์นี้วัดแค่การหาข้อความ ไม่ได้วัดความเข้าใจเอกสารยาว

### 3. ภาพสีล้วน

ถามสีของภาพ 6 สี สีละ 200 ภาพ เพื่อดูว่า Wisp กระทบงานภาพหรือไม่

| ตอบถูก | เดิม | Wisp | เดิม + MTP 3 | Wisp + MTP 3 |
|---|---:|---:|---:|---:|
| สีแดง | 180/200 | 183/200 | 174/200 | 168/200 |
| อีก 5 สีรวมกัน | 997/1,000 | 999/1,000 | 999/1,000 | 1,000/1,000 |
| คำถามข้อความ: แถบนอกสุดของธงชาติไทยสีอะไร | 52/60 | 52/60 | 36/60 | 37/60 |

- สีแดงตอบผิดทั้งตัวเดิมและ Wisp จึงไม่ใช่ผลจาก Wisp
- คำถามธงชาติถูกน้อยลงเมื่อเปิด MTP 3 ทั้งสองโมเดล เป็นหลักฐานจากคำถามเดียวและยังไม่รู้สาเหตุ ถ้าความถูกต้องสำคัญ ให้เทียบกับ `MTP_TOKENS=0` ก่อน

## อ่านตัวเลขอย่างไร

- **หลุดกลางข้อความ:** คำตอบที่มีอักษรต่างชาติซึ่งไม่อยู่ในคำถาม ไม่นับในวงเล็บ เครื่องหมายคำพูด ตาราง และโค้ด
- **คำอังกฤษแทรก:** คำอังกฤษตัวพิมพ์เล็กคั่นระหว่างอักษรไทยและไม่อยู่ในคำถาม นับศัพท์ที่ใช้ถูกต้องอย่าง recursive ด้วย จึงสูงกว่าการหลุดจริง
- ตัวให้คะแนนนี้ผมเขียนเอง ตัวเลขจึงเทียบกับคะแนนที่ iApp หรือ 9meo เผยแพร่โดยตรงไม่ได้ ผลแบบนับทุกตำแหน่งอยู่ใน [`results/ab_scores.txt`](results/ab_scores.txt)

## ข้อจำกัด

- Wisp ยังหลุดบ้าง เช่น "ค่า保险 ประกันภัย" และยังใส่จีนในวงเล็บ เช่น "จูหยวนจาง (朱元璋)" โดยตั้งใจ
- คำตอบภาษาอังกฤษไม่ดีขึ้น
- ไม่ได้วัดความถูกต้องของเนื้อหา, RAG, tool calling หลายขั้น, OCR และการรันบน SGLang
- `lm_head` ที่แก้ใช้ได้กับ Qwen4-35B-A3B-FP8 ที่มี `lm_head` ตรงกันเท่านั้น สคริปต์จะหยุดเองถ้า hash ไม่ตรง

## ทดสอบซ้ำ

```bash
hf download iapp/OpenThai-LangTest-v1 --repo-type dataset --include "lang*" --local-dir langtest && cd langtest
python3 ../tests/run_ab.py http://127.0.0.1:8003 qwen4-35b-a3b-th wisp nothink   # หรือ think
python3 ../tests/score_ab.py out langtest_v1.jsonl
python3 ../tests/smoke_live.py http://127.0.0.1:8003 qwen4-35b-a3b-th langtest_v1.jsonl live.jsonl
python3 ../tests/color_test.py http://127.0.0.1:8003 qwen4-35b-a3b-th wisp
```

## ไฟล์

| ไฟล์ | เนื้อหา |
|---|---|
| [`serving/build_th_checkpoint.py`](serving/build_th_checkpoint.py) | สร้าง checkpoint และตรวจ hash |
| [`serving/run-vllm.sh`](serving/run-vllm.sh) | ตัวอย่างการรัน vLLM |
| [`serving/token_scripts.py`](serving/token_scripts.py) | ตัวจำแนกอักษรที่ตัวให้คะแนนใช้ |
| [`tests/`](tests) | สคริปต์รันโจทย์ ให้คะแนน และทดสอบ service |
| [`results/`](results) | คะแนนและคำตอบดิบ (`mask1` คือแบน token, `live_1m_mtp3` คือ service จริง) |

## สิทธิ์การใช้งานของต้นทาง

โมเดลของ Qwen, 9meo, Centillex และ iApp ระบุเป็น Apache-2.0, โค้ด Wisp เป็น MIT และ OpenThai-LangTest-v1 เป็น CC BY-SA 4.0 repo นี้ไม่ได้แจกน้ำหนักโมเดลหรือโจทย์ซ้ำ ให้ดาวน์โหลดจากต้นทาง
