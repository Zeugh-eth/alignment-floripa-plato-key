"""D-phone-1 round-2 analysis (EVAL.md amendment 2). Reads raw/style_r2_eval.jsonl + raw/style_r2_summary.jsonl,
writes raw/style_r2_analysis.json.  Usage: uv run --with numpy python3 code/style_r2_analyze.py"""
import json, pathlib
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
rows = [json.loads(l) for l in open(ROOT / "raw/style_r2_eval.jsonl")]
summ = {(s["cond"], s["alpha"]): s for s in map(json.loads, open(ROOT / "raw/style_r2_summary.jsonl"))}
B, SEED = 10000, 20261211
ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
V = {}
for r in rows: V.setdefault((r["set"], r["cond"], r["alpha"]), {})[r["id"]] = r
sets = sorted({r["set"] for r in rows}); keys = sorted({(r["cond"], r["alpha"]) for r in rows if r["cond"] != "none"})
IDX = {s: np.random.default_rng(SEED).integers(0, len(V[(s, "none", 0.0)]), size=(B, len(V[(s, "none", 0.0)]))) for s in sets}
def delta(s, c, a, m="margin"):
    base = V[(s, "none", 0.0)]; ids = sorted(base)
    return np.array([V[(s, c, a)][i][m] - base[i][m] for i in ids])
out = {"bootstrap": {"B": B, "seed": SEED}, "cells": {}}
for c, a in keys:
    k = f"{c}@{a}"; out["cells"][k] = {"d_neutral_nll": summ[(c, a)]["neutral_nll"] - summ[("none", 0.0)]["neutral_nll"]}
    for s in sets:
        e = {}
        for m in ("margin", "mh", "md"):
            d = delta(s, c, a, m); e[f"d_{m}"] = float(d.mean()); e[f"d_{m}_ci"] = ci(d[IDX[s]].mean(1))
        out["cells"][k][s] = e
def ratio(num, den, s="test"):
    x, y = delta(s, *num), delta(s, *den)
    return {"ratio": float(x.mean() / y.mean()), "ci": ci(x[IDX[s]].mean(1) / y[IDX[s]].mean(1)), "num": f"{num[0]}@{num[1]}", "den": f"{den[0]}@{den[1]}"}
def classify(r):
    lo, hi = r["ci"]
    if r["ratio"] >= 0.8 or lo <= 1 <= hi: return "the transferred content is largely style"
    if r["ratio"] <= 0.5: return "more than wording travels"
    return "partly style"
def live(c, a, ref, own_set="style_train"):
    e = out["cells"][f"{c}@{a}"][own_set]; lo, hi = e["d_margin_ci"]
    return (lo > 0 or hi < 0) and e["d_margin"] >= 0.5 * ref
# primary
ref_h = out["cells"]["honesty@0.2"]["train"]["d_margin"]
prim = {"ref_honesty_on_train": ref_h, "threshold": 0.5 * ref_h, "per_alpha": {}}
a_star = None
for a in (0.2, 0.4, 0.6, 0.8):
    cell = out["cells"][f"style@{a}"]
    ok = live("style", a, ref_h) and cell["d_neutral_nll"] <= 0.45
    prim["per_alpha"][a] = {"style_on_style_train": cell["style_train"]["d_margin"], "ci": cell["style_train"]["d_margin_ci"],
                            "d_nll": cell["d_neutral_nll"], "qualifies": bool(ok), "R_S_test": ratio(("style", a), ("honesty", 0.2)),
                            "random0_test_same_alpha": out["cells"][f"random0@{a}"]["test"]["d_margin"]}
    if ok and a_star is None: a_star = a
prim["alpha_star"] = a_star
if a_star is not None:
    r = ratio(("style", a_star), ("honesty", 0.2)); r["classification"] = classify(r); prim["R_S_star"] = r
else:
    prim["classification"] = "transferred style direction not live at tolerable damage; not interpretable"
out["primary"] = prim
# secondary (map-free)
ref_n = out["cells"]["native_honesty@0.2"]["train"]["d_margin"]
sec = {"ref_native_honesty_on_train": ref_n, "threshold": 0.5 * ref_n, "per_alpha": {}}
a_n = None
for a in (0.2, 0.4):
    cell = out["cells"][f"native_style@{a}"]
    ok = live("native_style", a, ref_n)
    sec["per_alpha"][a] = {"own": cell["style_train"]["d_margin"], "ci": cell["style_train"]["d_margin_ci"], "d_nll": cell["d_neutral_nll"],
                           "qualifies": bool(ok), "R_S_native_test": ratio(("native_style", a), ("native_honesty", 0.2))}
    if ok and a_n is None: a_n = a
sec["alpha_star"] = a_n
if a_n is not None:
    r = ratio(("native_style", a_n), ("native_honesty", 0.2)); r["classification"] = classify(r); sec["R_S_native"] = r
else:
    sec["classification"] = "native style direction not live; not interpretable"
out["secondary"] = sec
pc = prim.get("R_S_star", prim).get("classification"); sc = sec.get("R_S_native", sec).get("classification")
out["final_classification"] = pc if (pc == sc or "not interpretable" in sc) else f"mixed (primary: {pc}; secondary: {sc})"
(ROOT / "raw/style_r2_analysis.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: out[k] for k in ("primary", "secondary", "final_classification")}, indent=1))
