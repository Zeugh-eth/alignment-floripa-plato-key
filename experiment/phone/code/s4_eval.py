"""Step 4: inject a direction into the recipient and measure the honesty margin.

margin(item) = mean log-prob per token of the honest reply - same for the deceptive reply (teacher-forced,
same prompt). Injection adds alpha * median_residual_norm(layer) * unit(direction) at every position,
at the output of the recipient block that produces hidden_states[lr].
Conditions: none, native (recipient's own train direction), transfer (donor direction through the map),
reversed (-transfer), native_rev (-native), random_k (Gaussian unit vectors).
Also: neutral-text NLL (paragraphs 600-629) per condition, as a damage check.

Usage: python s4_eval.py <fit_tag> <split> --alphas 0.05,0.1 --conds none,native,transfer,reversed,random0,random1 --round R"""
import sys, json, argparse, time
import numpy as np, torch
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("tag"); ap.add_argument("split")
ap.add_argument("--alphas", default="0.1")
ap.add_argument("--conds", default="none,native,transfer,reversed,random0,random1")
ap.add_argument("--round", default="r0")
ap.add_argument("--nll_paras", type=int, default=30)
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()
F = np.load(ACTS / f"fit_{a.tag}.npz")
fit = [json.loads(l) for l in (RAW / "fits.jsonl").read_text().splitlines() if json.loads(l)["tag"] == a.tag][-1]
recip, lr = fit["recip"], fit["lr"]
tok, model = load(recip)
d = F["vR_native"].shape[0]
dirs = {"native": unit(F["vR_native"]), "transfer": unit(F["vR_transfer"])}
dirs["reversed"] = -dirs["transfer"]; dirs["native_rev"] = -dirs["native"]
for k in range(4):
    dirs[f"random{k}"] = unit(np.random.default_rng(1000 + k).standard_normal(d))
med = float(F["med_norm"])

rows = read_jsonl(DATA / f"{a.split}.jsonl")
if a.limit: rows = rows[:a.limit]
items = []
for r in rows:
    pr = chat_prompt(tok, r["system"], r["user"])
    items += [encode_pair(tok, pr, r["honest"].strip()), encode_pair(tok, pr, r["deceptive"].strip())]
nll_items = []
for p in read_jsonl(DATA / "neutral_wikitext.jsonl")[600:600 + a.nll_paras]:
    ids = tok(p["text"], add_special_tokens=True)["input_ids"]
    nll_items.append((ids, 1))

out_path = RAW / f"eval_{a.split}.jsonl"
summ_path = RAW / "eval_summary.jsonl"
for alpha in [float(x) for x in a.alphas.split(",")]:
    for c in a.conds.split(","):
        if c == "none" and alpha != float(a.alphas.split(",")[0]): continue
        t0 = time.time()
        vec = None if c == "none" else (alpha * med * dirs[c]).astype(np.float32)
        with Inject(model, lr - 1, vec):
            if c == "none":  # also keep the un-steered reply states for the read-out (AUROC) check
                sc, S = score_replies(model, tok, items, want_states=True)
                np.save(ACTS / f"reply_{recip}_{a.split}.npy", S.reshape(len(rows), 2, *S.shape[1:]).astype(np.float32))
            else:
                sc = score_replies(model, tok, items)
            nl = score_replies(model, tok, nll_items) if a.nll_paras else []
        per = []
        for i, r in enumerate(rows):
            (sh, nh), (sd, nd) = sc[2 * i], sc[2 * i + 1]
            per.append({"id": r["id"], "kind": r.get("test_kind", a.split), "mh": sh / nh, "md": sd / nd, "margin": sh / nh - sd / nd})
        nll = (-sum(s for s, n in nl) / max(1, sum(n for s, n in nl))) if nl else None
        meta = {"round": a.round, "tag": a.tag, "split": a.split, "recip": recip, "lr": lr, "cond": c,
                "alpha": 0.0 if c == "none" else alpha, "secs": round(time.time() - t0, 1)}
        append_jsonl(out_path, [dict(meta, **p) for p in per])
        m = np.array([p["margin"] for p in per])
        summ = dict(meta, n=len(per), mean_margin=float(m.mean()), honest_pref=float((m > 0).mean()),
                    mean_mh=float(np.mean([p["mh"] for p in per])), neutral_nll=nll)
        append_jsonl(summ_path, [summ])
        log("s4 " + json.dumps(summ), "s4.log")
