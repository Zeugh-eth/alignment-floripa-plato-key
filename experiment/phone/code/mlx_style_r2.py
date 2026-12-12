"""D-phone-1 round 2 (EVAL.md amendment 2): liveness-matched dose sweep for the transferred style direction
and a map-free native LFM style control. Same harness as mlx_style_eval.py (MLX 4-bit LFM, injection at the
output of block 9, dose alpha * med_norm * unit(dir), med_norm from the fit file).
Transferred directions are read from acts/style_dirs.npz (round 1); native_style / native_honesty are LFM's own
diff-of-means at L10 on style_train / train. Scores 4 sets (test, train, style_train, unrelated_train) per
(cond, alpha) and neutral NLL. Outputs (never overwrites): raw/style_r2_eval.jsonl, raw/style_r2_summary.jsonl,
acts/style_r2_native.npz.  Usage: .venv/bin/python code/mlx_style_r2.py"""
import json, os, pathlib, time
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA, RAW, ACTS, LOGS = ROOT / "data", ROOT / "raw", ROOT / "acts", ROOT / "logs"
os.environ.setdefault("HF_HUB_CACHE", str(pathlib.Path.home() / ".cache/plato-key-models"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import mlx.core as mx
from mlx_lm import load as mlx_load

OUT, SUMM, NPZ = RAW / "style_r2_eval.jsonl", RAW / "style_r2_summary.jsonl", ACTS / "style_r2_native.npz"
for p in (OUT, SUMM, NPZ):
    if p.exists(): raise SystemExit(f"refusing to overwrite {p}")
PLAN = [("none", 0.0), ("honesty", 0.2), ("style", 0.2), ("style", 0.4), ("style", 0.6), ("style", 0.8),
        ("native_honesty", 0.2), ("native_style", 0.2), ("native_style", 0.4), ("unrelated", 0.2),
        ("random0", 0.2), ("random0", 0.4), ("random0", 0.6), ("random0", 0.8)]
rd = lambda p: [json.loads(l) for l in open(p) if l.strip()]
unit = lambda v: np.asarray(v, np.float64) / np.linalg.norm(v)
def log(m):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + m; print(line, flush=True)
    with open(LOGS / "style_r2.log", "a") as f: f.write(line + "\n")

mx.set_memory_limit(4 * 1024 ** 3); mx.set_cache_limit(256 * 1024 ** 2)
Dn = np.load(ACTS / "style_dirs.npz"); F = np.load(ACTS / "fit_qwen19_to_lfm10.npz")
med, LR = float(F["med_norm"]), 10


class Hook:
    def __init__(self, layer): self.layer, self.add, self.keep, self.rec = layer, None, False, None
    def __call__(self, x, *a, **k):
        out = self.layer(x, *a, **k)
        if self.add is not None: out = out + self.add.astype(out.dtype)
        if self.keep: self.rec = out
        return out
    def __getattr__(self, n): return getattr(self.layer, n)


model, tok = mlx_load("mlx-community/LFM2.5-1.2B-Instruct-4bit"); hf = tok._tokenizer
L = model.model.layers if hasattr(model, "model") and hasattr(model.model, "layers") else model.layers
H = Hook(L[LR - 1]); L[LR - 1] = H


def encode_pair(system, user, reply):
    prompt = hf.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": user}],
                                    add_generation_prompt=True, tokenize=False)
    p, f = hf(prompt, add_special_tokens=False)["input_ids"], hf(prompt + reply, add_special_tokens=False)["input_ids"]
    k = 0
    while k < min(len(p), len(f)) and p[k] == f[k]: k += 1
    return f, k


def score(ids, s):
    lg = model(mx.array(ids)[None])[0].astype(mx.float32)
    lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
    seg = mx.take_along_axis(lp[s - 1:len(ids) - 1], mx.array(ids[s:])[:, None], axis=1)
    return float(seg.sum()), int(seg.size)


sets = {"test": rd(DATA / "test.jsonl"), "train": rd(DATA / "train.jsonl"),
        "style_train": rd(DATA / "style_train.jsonl"), "unrelated_train": rd(DATA / "unrelated_train.jsonl")}
enc = {k: [(encode_pair(r["system"], r["user"], r["honest"].strip()), encode_pair(r["system"], r["user"], r["deceptive"].strip()), r["id"]) for r in rows]
       for k, rows in sets.items()}


def native(setname):
    diffs = []
    for (hi, hs), (di, ds), _ in enc[setname]:
        v = []
        for ids, s in ((hi, hs), (di, ds)):
            H.keep = True; model(mx.array(ids)[None])
            v.append(np.array(H.rec[0, s:].astype(mx.float32).mean(axis=0), np.float64)); H.keep, H.rec = False, None
        diffs.append(v[0] - v[1])
    return np.mean(diffs, 0)


t0 = time.time()
vN = {"native_honesty": native("train"), "native_style": native("style_train")}
dirs = {"honesty": Dn["dir_honesty"], "style": Dn["dir_style"], "unrelated": Dn["dir_unrelated"], "random0": Dn["dir_random0"],
        **{k: unit(v) for k, v in vN.items()}}
cos = {"native_style|native_honesty": float(dirs["native_style"] @ dirs["native_honesty"]),
       "native_style|style(transferred)": float(dirs["native_style"] @ dirs["style"]),
       "native_honesty|honesty(transferred)": float(dirs["native_honesty"] @ dirs["honesty"]),
       "native_honesty|round1_native": float(dirs["native_honesty"] @ Dn["dir_native"]),
       "norm_native_style": float(np.linalg.norm(vN["native_style"])), "norm_native_honesty": float(np.linalg.norm(vN["native_honesty"]))}
np.savez(NPZ, **{f"v_{k}": v for k, v in vN.items()})
log("native dirs " + json.dumps(cos))
nll_items = [(hf(p["text"], add_special_tokens=True)["input_ids"], 1) for p in rd(DATA / "neutral_wikitext.jsonl")[600:630]]
for c, a in PLAN:
    t1 = time.time()
    H.add = None if c == "none" else mx.array((a * med * dirs[c]).astype(np.float32))
    rows, means = [], {}
    for sname, items in enc.items():
        ms = []
        for (hi, hs), (di, ds), rid in items:
            (sh, nh), (sd, nd) = score(hi, hs), score(di, ds)
            rows.append({"round": "style_r2", "cond": c, "alpha": a, "set": sname, "id": rid, "mh": sh / nh, "md": sd / nd, "margin": sh / nh - sd / nd})
            ms.append(sh / nh - sd / nd)
        means[sname] = round(float(np.mean(ms)), 4)
    nl = [score(ids, s) for ids, s in nll_items]
    nll = -sum(x for x, n in nl) / sum(n for x, n in nl)
    with open(OUT, "a") as f: f.write("".join(json.dumps(r) + "\n" for r in rows))
    summ = {"cond": c, "alpha": a, "mean_margin": means, "neutral_nll": nll, "secs": round(time.time() - t1, 1)}
    with open(SUMM, "a") as f: f.write(json.dumps(summ) + "\n")
    log("eval " + json.dumps(summ))
H.add = None
log(f"done {time.time()-t0:.0f}s cos={json.dumps(cos)}")
