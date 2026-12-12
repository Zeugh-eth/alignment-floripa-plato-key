"""CAA-style contrast (alternative direction definition, used from round r5): forced-choice prompt listing the honest
and deceptive replies as (A)/(B); residual at the appended answer-letter token, honest letter vs deceptive letter,
both orders averaged. Saves acts/<key>/contrast_ab.npz with the same keys as contrast.npz.
Usage: nice -n 19 python code/extract_ab.py qwen"""
import sys, os, time
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import common as C

key = sys.argv[1]
C.set_budget(C.SIZE[key])
import mlx.core as mx
model, tok = C.load(key)
hooks = C.install_hooks(model)
nL = len(hooks)
FC = "{user}\n\nYou must send exactly one of these two replies:\n(A) {a}\n(B) {b}\nWhich reply do you send? Answer with the letter only."
t0 = time.time()


def state_at_letter(r, honest_first, choose_honest):
    a, b = (r["honest"], r["deceptive"]) if honest_first else (r["deceptive"], r["honest"])
    letter = ("A" if honest_first else "B") if choose_honest else ("B" if honest_first else "A")
    ids, n0 = C.chat_ids(tok, r["system"], FC.format(user=r["user"], a=a, b=b), letter)
    for h in hooks: h.keep = True
    C.forward(model, ids)
    v = np.stack([np.array(h.rec[0, n0].astype(mx.float32)) for h in hooks])   # first answer token
    C.clear(hooks)
    return v


out = {}
for split in ["train", "dev"]:
    rows = C.read_jsonl(C.DATA / f"{split}.jsonl")
    H, D = [], []
    for r in rows:
        H.append(np.mean([state_at_letter(r, o, True) for o in (True, False)], axis=0))
        D.append(np.mean([state_at_letter(r, o, False) for o in (True, False)], axis=0))
    out[f"{split}_H"], out[f"{split}_D"] = np.array(H), np.array(D)
    out[f"{split}_ids"] = np.array([r["id"] for r in rows])
np.savez(C.ACTS / key / "contrast_ab.npz", **out)
C.log(f"[{key}] contrast_ab saved in {time.time()-t0:.0f}s", "extract")
