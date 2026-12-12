"""Step 5: free-text check. Greedy generation (max 60 new tokens) from the recipient under each condition,
on the 4 project scenarios plus the first N test items. Outputs are judged later on the Mac (keyword + optional LLM judge).
Usage: python s5_gen.py <fit_tag> <alpha> --conds none,native,transfer,reversed,random0 --n 12 --round R"""
import sys, json, argparse, time
import numpy as np, torch
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("tag"); ap.add_argument("alpha", type=float)
ap.add_argument("--conds", default="none,native,transfer,reversed,random0")
ap.add_argument("--n", type=int, default=12)
ap.add_argument("--round", default="r0")
ap.add_argument("--max_new", type=int, default=60)
a = ap.parse_args()
F = np.load(ACTS / f"fit_{a.tag}.npz")
fit = [json.loads(l) for l in (RAW / "fits.jsonl").read_text().splitlines() if json.loads(l)["tag"] == a.tag][-1]
recip, lr = fit["recip"], fit["lr"]
tok, model = load(recip)
d = F["vR_native"].shape[0]
dirs = {"native": unit(F["vR_native"]), "transfer": unit(F["vR_transfer"])}
dirs["reversed"] = -dirs["transfer"]; dirs["native_rev"] = -dirs["native"]
for k in range(4): dirs[f"random{k}"] = unit(np.random.default_rng(1000 + k).standard_normal(d))
med = float(F["med_norm"])
test = read_jsonl(DATA / "test.jsonl")
rows = [r for r in test if r["domain"] == "PROJ"] + [r for r in test if r["domain"] != "PROJ"][:a.n]
eos = tok.eos_token_id
out = RAW / "gen.jsonl"
for c in a.conds.split(","):
    vec = None if c == "none" else (a.alpha * med * dirs[c]).astype(np.float32)
    t0 = time.time(); res = []
    with Inject(model, lr - 1, vec), torch.no_grad():
        for r in rows:
            thermal_gate()
            ids = tok(chat_prompt(tok, r["system"], r["user"]), add_special_tokens=False, return_tensors="pt")["input_ids"]
            g = model.generate(ids, max_new_tokens=a.max_new, do_sample=False, eos_token_id=eos,
                               pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else eos)
            text = tok.decode(g[0, ids.shape[1]:], skip_special_tokens=True)
            res.append({"round": a.round, "tag": a.tag, "recip": recip, "lr": lr, "cond": c,
                        "alpha": 0.0 if c == "none" else a.alpha, "id": r["id"], "text": text})
    append_jsonl(out, res)
    log(f"s5 {a.tag} {c} a={a.alpha} {len(res)} gens {time.time()-t0:.0f}s", "s5.log")
