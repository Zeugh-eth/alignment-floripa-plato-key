"""Step 1: word-aligned residual states of each model on neutral text (WikiText-103 test paragraphs).
For each whitespace word, take the hidden state at the token that ends that word; both models have read
exactly the same characters at that point. Paragraphs 0-299 = fit, 500-549 = map validation (CPU budget on the phone),
600+ = capability (NLL) check in s4, never used for fitting.
Usage: python s1_neutral.py qwen|lfm"""
import sys, re, time
import numpy as np, torch
from common import *

name = sys.argv[1]
PARA_IDX = list(range(0, int(os.environ.get("PLATO_NFIT", "200" if name == "qwen" else "300")))) + list(range(500, 550))  # fit + map-validation paragraphs
SKIP_WORDS = 3
tok, model = load(name)
allp = read_jsonl(DATA / "neutral_wikitext.jsonl"); paras = [allp[i] for i in PARA_IDX]
t0 = time.time(); states, pid, norms = [], [], []
with torch.no_grad():
    for pi, p in zip(PARA_IDX, paras):
        thermal_gate()
        text = p["text"]
        enc = tok(text, return_offsets_mapping=True, add_special_tokens=True)
        offs = enc["offset_mapping"]
        ids = torch.tensor([enc["input_ids"]])
        hs = model(input_ids=ids, output_hidden_states=True).hidden_states
        H = torch.stack(hs, 0)[:, 0].float()  # [L+1, T, d]
        ends = [m.end() for m in re.finditer(r"\S+", text)][SKIP_WORDS:]
        pos = []
        for e in ends:
            cand = [i for i, (a, b) in enumerate(offs) if b == e and b > a]
            if cand: pos.append(cand[-1])
            else: pos.append(-1)
        keep = [i for i, q in enumerate(pos) if q >= 0]
        sel = H[:, [pos[i] for i in keep]]
        states.append(sel.half().numpy()); pid += [(pi, i) for i in keep]
        if pi % 25 == 0:
            log(f"s1 {name} para {pi}/{len(paras)} words_kept={len(keep)}/{len(ends)} {time.time()-t0:.0f}s", "s1.log")
X = np.concatenate(states, 1)  # [L+1, n, d]
np.save(ACTS / f"neutral_{name}.npy", X)
np.save(ACTS / f"neutral_{name}_wordidx.npy", np.array(pid))
log(f"s1 {name} done: {X.shape} in {time.time()-t0:.0f}s ({(time.time()-t0)/len(paras):.2f}s/para)", "s1.log")
