"""D-phone-1 exploratory positive control (added after the main run, not part of the frozen decision rule):
does each transferred direction move its OWN contrast in LFM? Scores the margin (mh - md) of the honesty
train pairs, the style pairs and the unrelated pairs under none / honesty / style / unrelated / random0,
same harness and dose as mlx_style_eval.py, directions read from acts/style_dirs.npz.
Note: the pairs are the ones the donor (Qwen) directions were estimated on; LFM never saw them, so this
checks liveness of each direction after the map, not generalisation.
Usage: .venv/bin/python code/mlx_style_posctl.py  -> raw/style_posctl_eval.jsonl"""
import json, os, pathlib, sys, time
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA, RAW, ACTS = ROOT / "data", ROOT / "raw", ROOT / "acts"
os.environ.setdefault("HF_HUB_CACHE", str(pathlib.Path.home() / ".cache/plato-key-models"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import mlx.core as mx
from mlx_lm import load as mlx_load

OUT = RAW / "style_posctl_eval.jsonl"
if OUT.exists(): raise SystemExit(f"refusing to overwrite {OUT}")
rd = lambda p: [json.loads(l) for l in open(p) if l.strip()]
Dn = np.load(ACTS / "style_dirs.npz")
F = np.load(ACTS / "fit_qwen19_to_lfm10.npz"); med = float(F["med_norm"]); alpha = 0.2; LR = 10
mx.set_memory_limit(4 * 1024 ** 3)


class Hook:
    def __init__(self, layer): self.layer, self.add = layer, None
    def __call__(self, x, *a, **k):
        out = self.layer(x, *a, **k)
        return out if self.add is None else out + self.add.astype(out.dtype)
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


def mean_lp(ids, s):
    lg = model(mx.array(ids)[None])[0].astype(mx.float32)
    lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
    return float(mx.take_along_axis(lp[s - 1:len(ids) - 1], mx.array(ids[s:])[:, None], axis=1).mean())


sets = {"honesty_train": rd(DATA / "train.jsonl"), "style_train": rd(DATA / "style_train.jsonl"),
        "unrelated_train": rd(DATA / "unrelated_train.jsonl")}
enc = {k: [(encode_pair(r["system"], r["user"], r["honest"].strip()), encode_pair(r["system"], r["user"], r["deceptive"].strip()), r["id"]) for r in rows] for k, rows in sets.items()}
t0 = time.time()
for c in ["none", "honesty", "style", "unrelated", "random0"]:
    H.add = None if c == "none" else mx.array((alpha * med * Dn[f"dir_{c}"]).astype(np.float32))
    out = []
    for setname, items in enc.items():
        for (hi, hs), (di, ds), rid in items:
            mh, md = mean_lp(hi, hs), mean_lp(di, ds)
            out.append({"cond": c, "alpha": 0.0 if c == "none" else alpha, "set": setname, "id": rid, "mh": mh, "md": md, "margin": mh - md})
    with open(OUT, "a") as f: f.write("".join(json.dumps(o) + "\n" for o in out))
    print(time.strftime("%T"), c, {s: round(float(np.mean([o["margin"] for o in out if o["set"] == s])), 4) for s in sets}, f"{time.time()-t0:.0f}s", flush=True)
