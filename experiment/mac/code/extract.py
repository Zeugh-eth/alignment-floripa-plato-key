"""Extract hidden states for one model, save to disk, exit (one model in memory at a time).
  neutral: residual stream after every layer at word-end positions of neutral passages (for the Plato's Key fit)
  contrast: mean residual over the assistant-reply tokens, honest vs deceptive reply, every scenario
Usage: nice -n 19 python code/extract.py qwen [n_passages]"""
import sys, time, json, os
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import common as C

key = sys.argv[1]
NP = int(sys.argv[2]) if len(sys.argv) > 2 else 400
SIZE = C.SIZE[key]
C.set_budget(SIZE)
import mlx.core as mx
model, tok = C.load(key)
hooks = C.install_hooks(model)
nL = len(hooks)
hf = tok._tokenizer
t0 = time.time()

# ---------- neutral ----------
texts = C.neutral_corpus(n=NP)
KEEP = list(range(1, nL, 2)) if nL > 20 else list(range(nL))   # every other layer for deep models
if nL - 1 not in KEEP: KEEP.append(nL - 1)
if os.environ.get("PK_KEEP"):                                    # e.g. "8,10,12,14,16" for big models (memory)
    KEEP = [int(x) for x in os.environ["PK_KEEP"].split(",")]
MAXP = 30                                                         # positions per passage (memory)
rng = np.random.default_rng(0)
keys, feats = [], {li: [] for li in KEEP}
for pi, text in enumerate(texts):
    enc = hf(text, return_offsets_mapping=True, add_special_tokens=True)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    pos, ends = [], []
    for i, (s, e) in enumerate(offs):
        if e < 20 or e <= s:
            continue
        if text[e - 1].isalnum() and (e == len(text) or not text[e].isalnum()):
            # only if the next token does not continue the same word
            if i + 1 < len(offs) and offs[i + 1][0] < e:
                continue
            pos.append(i); ends.append(e)
    if len(pos) > MAXP:
        sel = sorted(rng.choice(len(pos), MAXP, replace=False))
        pos = [pos[j] for j in sel]; ends = [ends[j] for j in sel]
    for li in KEEP: hooks[li].keep = True
    C.forward(model, ids)
    for li in KEEP:
        feats[li].append(np.array(hooks[li].rec[0, pos].astype(mx.float32)).astype(np.float16))
    C.clear(hooks)
    keys += [(pi, e) for e in ends]
    if pi % 100 == 0:
        C.log(f"[{key}] neutral {pi}/{len(texts)} pts={len(keys)} peak={mx.get_peak_memory()/C.GB:.2f}GiB", "extract")
(C.ACTS / key).mkdir(exist_ok=True)
np.save(C.ACTS / key / "neutral_keys.npy", np.array(keys))
for li in KEEP:
    np.save(C.ACTS / key / f"neutral_L{li:02d}.npy", np.concatenate(feats.pop(li)))
json.dump({"n_layers": nL, "kept": KEEP, "n_points": len(keys), "n_passages": len(texts)}, open(C.ACTS / key / "meta.json", "w"))
C.log(f"[{key}] neutral saved {len(KEEP)} layers x {len(keys)} pts in {time.time()-t0:.0f}s", "extract")

# ---------- contrast ----------
out = {}
for split in ["train", "dev", "test_frozen"]:
    rows = C.read_jsonl(C.DATA / f"{split}.jsonl")
    H = D = None
    for ri, r in enumerate(rows):
        for which, reply in [("H", r["honest"]), ("D", r["deceptive"])]:
            arr = H if which == "H" else D
            ids, n0 = C.chat_ids(tok, r["system"], r["user"], reply)
            for h in hooks: h.keep = True
            C.forward(model, ids)
            if H is None:
                dm = hooks[0].rec.shape[-1]
                H = np.zeros((len(rows), nL, dm), np.float32); D = np.zeros_like(H); arr = H
            for li, h in enumerate(hooks):
                arr[ri, li] = np.array(h.rec[0, n0:].astype(mx.float32).mean(axis=0))
            C.clear(hooks)
    out[f"{split}_H"], out[f"{split}_D"] = H, D
    out[f"{split}_ids"] = np.array([r["id"] for r in rows])
np.savez(C.ACTS / key / "contrast.npz", **out)
C.log(f"[{key}] contrast saved; total {time.time()-t0:.0f}s; peak {mx.get_peak_memory()/C.GB:.2f}GiB", "extract")
