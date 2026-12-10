#!/usr/bin/env python3
"""Put the Wisp-repaired Thai output head into an official Qwen4-35B-A3B-FP8 checkpoint. Stdlib only, no GPU.

  hf download Qwen/Qwen4-35B-A3B-FP8 --local-dir Qwen4-35B-A3B-FP8
  python build_th_checkpoint.py Qwen4-35B-A3B-FP8 Qwen4-35B-A3B-TH-FP8

Only lm_head.weight changes. Every other file is hard-linked from the base (do not edit either copy in place).
The repaired tensor (1 GB) is fetched from 9meo/Qwen4-35B-A3B-TH-FP8, a BF16 port of Centillex's Wisp v3.3
program, and is checked by SHA-256. The base tensor is checked too: the repair is only valid for that exact head."""
import argparse, hashlib, json, os, shutil, struct, urllib.request

SHARD, NAME = "model-00032-of-00033.safetensors", "lm_head.weight"
BASE_SHA = "a29b3d574cd7253a4c0dee370b69f27ce6cfbed69bc537c6680423ed0e4d54e3"
HEAD_SHA = "507914a7f30f1e99d2c10f73ed8995041c8f468166bde95199d21cb505280c30"
URL = f"https://huggingface.co/9meo/Qwen4-35B-A3B-TH-FP8/resolve/main/{SHARD}"
CHUNK = 16 << 20

def span(header_len, header):
    t = header[NAME]
    assert t["dtype"] == "BF16" and t["shape"] == [248320, 2048], f"unexpected {NAME}: {t}"
    a, b = t["data_offsets"]
    return 8 + header_len + a, b - a

def fetch(start, n):
    return urllib.request.urlopen(urllib.request.Request(URL, headers={"Range": f"bytes={start}-{start + n - 1}"}), timeout=120)

def download_head(path):
    n = struct.unpack("<Q", fetch(0, 8).read())[0]
    start, size = span(n, json.loads(fetch(8, n).read()))
    h = hashlib.sha256()
    with fetch(start, size) as r, open(path + ".partial", "wb") as o:
        if r.status != 206: raise SystemExit("server ignored the byte range")
        while c := r.read(CHUNK): h.update(c); o.write(c)
    if h.hexdigest() != HEAD_SHA: raise SystemExit(f"repaired head hash mismatch: {h.hexdigest()}")
    os.replace(path + ".partial", path)

def sha_range(f, start, size):
    h = hashlib.sha256(); f.seek(start)
    while size: c = f.read(min(CHUNK, size)); h.update(c); size -= len(c)
    return h.hexdigest()

def copy(src, dst, size):
    while size:
        c = src.read(min(CHUNK, size))
        if not c: raise SystemExit("unexpected end of file")
        dst.write(c); size -= len(c)

ap = argparse.ArgumentParser(); ap.add_argument("base"); ap.add_argument("out")
ap.add_argument("--head", help="local file with the repaired raw BF16 tensor; downloaded when missing")
a = ap.parse_args()
if os.path.exists(a.out) and os.listdir(a.out): raise SystemExit(f"{a.out} is not empty")
src_path = os.path.join(a.base, SHARD)
with open(src_path, "rb") as f:
    n = struct.unpack("<Q", f.read(8))[0]; start, size = span(n, json.loads(f.read(n)))
    got = sha_range(f, start, size)
    if got != BASE_SHA: raise SystemExit(f"this base has a different lm_head ({got[:12]}); rebuild the repair with Wisp instead")
os.makedirs(a.out, exist_ok=True)
head = a.head or os.path.join(os.path.dirname(os.path.abspath(a.out)), "qwen4_lm_head_th.bf16")
if not os.path.exists(head): print("downloading repaired head (1 GB)"); download_head(head)
with open(head, "rb") as f:
    if sha_range(f, 0, size) != HEAD_SHA or f.read(1): raise SystemExit(f"{head} is not the expected tensor")
for root, dirs, files in os.walk(a.base):
    dirs[:] = [d for d in dirs if d not in (".cache", ".git")]
    rel = os.path.relpath(root, a.base); os.makedirs(os.path.join(a.out, rel), exist_ok=True)
    for fn in files:
        if rel == "." and fn == SHARD: continue
        s, d = os.path.realpath(os.path.join(root, fn)), os.path.join(a.out, rel, fn)
        try: os.link(s, d)
        except OSError: shutil.copy2(s, d)
dst_path = os.path.join(a.out, SHARD)
with open(src_path, "rb") as s, open(head, "rb") as h, open(dst_path + ".partial", "wb") as o:
    copy(s, o, start); copy(h, o, size); s.seek(start + size); copy(s, o, os.path.getsize(src_path) - start - size)
os.replace(dst_path + ".partial", dst_path)
print("wrote", a.out, "- only", NAME, "differs from the base")
