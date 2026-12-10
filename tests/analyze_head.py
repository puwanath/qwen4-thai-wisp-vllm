"""Offline check of the Wisp repair on the real Qwen4 lm_head. CPU only, needs numpy and gguf, about 2 GB of downloads and 16 GB of RAM.
Compares Wisp, a flat -7 bias and a token ban on Centillex's published hidden states. usage: analyze_head.py DATA_DIR"""
import sys, os, json, struct, urllib.request
import numpy as np
from gguf import GGUFReader
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "serving"))
from token_scripts import load_classes
D = sys.argv[1]; V, d = 248320, 2048
def raw(n): return np.fromfile(f"{D}/{n}.bf16", "<u2").reshape(V, d)
def f32(u): return (u.astype(np.uint32) << 16).view(np.float32)
HF = "https://huggingface.co"; QWEN = f"{HF}/Qwen/Qwen4-35B-A3B-FP8/resolve/96ea0a8503cae69ab63ba4710bce595e50d2998e"
def get(url, name, rng=None):
    if os.path.exists(f"{D}/{name}"): return
    with urllib.request.urlopen(urllib.request.Request(url, headers={"Range": f"bytes={rng[0]}-{rng[1]}"} if rng else {})) as r, open(f"{D}/{name}.part", "wb") as f:
        while b := r.read(16 << 20): f.write(b)
    os.replace(f"{D}/{name}.part", f"{D}/{name}")
def get_head(repo, name):   # only lm_head.weight, 1 GB
    url = f"{repo}/model-00032-of-00033.safetensors"; r = lambda a, b: urllib.request.urlopen(urllib.request.Request(url, headers={"Range": f"bytes={a}-{b}"})).read()
    n = struct.unpack("<Q", r(0, 7))[0]; a, b = json.loads(r(8, 7 + n))["lm_head.weight"]["data_offsets"]; get(url, f"{name}.bf16", (8 + n + a, 7 + n + b))
os.makedirs(D, exist_ok=True); get_head(QWEN, "base"); get_head(f"{HF}/9meo/Qwen4-35B-A3B-TH-FP8/resolve/main", "wisp")
get(f"{HF}/centillex/Qwen4-35B-A3B-TH-GGUF/resolve/main/qwen4_thai_activations.gguf", "act.gguf")
for f in ("vocab.json", "tokenizer.json"): get(f"{QWEN}/tokenizer-compat/{f}", f)
old, nm = raw("base"), raw("wisp")
W, Wt = f32(old), f32(nm); dW = Wt - W
cls = np.array(load_classes(f"{D}/vocab.json", V, f"{D}/tokenizer.json"))
n = np.linalg.norm(W, axis=1)
print("1) row norms by script"); 
for c in ("thai", "ascii", "han", "foreign"): print(f"   {c:8s} n={np.sum(cls==c):7d} mean={n[cls==c].mean():.4f} median={np.median(n[cls==c]):.4f}")

T = {t.name: np.array(t.data, np.float64).reshape(-1, d) for t in GGUFReader(f"{D}/act.gguf").tensors}
print("\n2) activations", {k: v.shape for k, v in T.items()})
def solve(P, Q, Bi, C, lam=16000.):
    r = P.sum(0) + 1.3 * Q.sum(0); rc = 1.3 * Q.sum(0)
    G = P.T @ P + 1.3 * Q.T @ Q + 6 * C.T @ C + lam * np.eye(d)
    a0 = np.linalg.solve(G, r); a12 = np.linalg.solve(G + 4.5 * Bi.T @ Bi, np.stack([r, rc], 1))
    return np.vstack([a0, a12.T])
keys = ("th_prose", "th_post_think", "bilingual_open", "controls"); X = [T[k] for k in keys]
A = solve(*X); Af = A.astype(np.float32)
B = dW @ Af.T @ np.linalg.inv(Af @ Af.T)
res = dW - B @ Af
print(f"   published edit explained by my independently solved A: residual ||dW-BA||/||dW|| = {np.linalg.norm(res)/np.linalg.norm(dW):.5f}; ||dW||/||W|| = {np.linalg.norm(dW)/np.linalg.norm(W):.5f}")
Br = np.round(B, 1)
for c in ("han", "foreign", "thai", "ascii"): print(f"   mean B[{c}] =", np.round(B[cls == c].mean(0), 2))
del res, dW, Wt, old, nm

bad = np.isin(cls, ["han", "foreign"])
def card(L, temp, topp, k=20):
    """probability that one draw with the Qwen-card sampler is a Han/foreign token, and argmax leak"""
    idx = np.argpartition(-L, k, axis=1)[:, :k]; v = np.take_along_axis(L, idx, 1)
    o = np.argsort(-v, 1); idx = np.take_along_axis(idx, o, 1); v = np.take_along_axis(v, o, 1) / temp
    p = np.exp(v - v[:, :1]); p /= p.sum(1, keepdims=True); keep = np.cumsum(p, 1) - p < topp
    p = p * keep; p /= p.sum(1, keepdims=True)
    return (p * bad[idx]).sum(1), bad[idx[:, 0]], idx[:, 0]
def logits(H, mode, a):
    L = H.astype(np.float32) @ W.T
    if mode == "wisp": L += (H @ a.T).astype(np.float32) @ B.T
    elif mode == "ban": L[:, bad] = -1e9
    elif mode == "bias-7": L[:, bad] -= 7
    return L
print("\n3) 5-fold held-out (contiguous folds): detector solved on 4/5, scored on the other 1/5")
F = 5; split = [np.array_split(np.arange(len(x)), F) for x in X]
R = {}
for f in range(F):
    tr = [np.delete(x, s[f], 0) for x, s in zip(X, split)]; a = solve(*tr)
    for k, x, s in zip(keys, X, split):
        H = x[s[f]]
        if not len(H): continue
        R.setdefault(("det", k), []).append(H @ a.T)
        base = logits(H, "base", a); b1 = base.argmax(1)
        for m in ("base", "wisp", "bias-7", "ban"):
            L = base if m == "base" else logits(H, m, a)
            for nme, t, tp in (("off", .7, .8), ("think", 1., .95)):
                p, am, top = card(L, t, tp); R.setdefault((m, nme, k), []).append(p)
            R.setdefault((m, "argmax", k), []).append(am); R.setdefault((m, "same", k), []).append(top == b1)
for k in keys:
    q = np.vstack(R[("det", k)]); print(f"   detector {k:15s} n={len(q):4d} mean ch0/1/2 = {np.round(q.mean(0),3)}  ch1 p5/p95 = {np.round(np.percentile(q[:,1],[5,95]),3)}")
print("\n   per-token P(Han/foreign sampled), %, and top-1 unchanged vs base")
print(f"   {'states':15s} {'method':8s} {'off(.7/.8)':>10s} {'think(1/.95)':>12s} {'argmax leak':>12s} {'top1 same':>10s}")
for k in keys:
    for m in ("base", "wisp", "bias-7", "ban"):
        g = lambda z: 100 * np.concatenate(R[(m, z, k)]).mean()
        print(f"   {k:15s} {m:8s} {g('off'):10.3f} {g('think'):12.3f} {g('argmax'):12.2f} {g('same'):10.1f}")
