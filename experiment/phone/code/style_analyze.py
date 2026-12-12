"""D-phone-1 analysis: paired bootstrap CIs per condition, style/unrelated ratios, frozen decision rule.
Reads raw/<prefix>_eval_test.jsonl and raw/<prefix>_summary.jsonl; writes raw/<prefix>_analysis.json.
Usage: uv run python3 code/style_analyze.py [prefix]"""
import json, sys, pathlib
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
P = sys.argv[1] if len(sys.argv) > 1 else "style"
rows = [json.loads(l) for l in open(ROOT / f"raw/{P}_eval_test.jsonl")]
summ = {json.loads(l)["cond"]: json.loads(l) for l in open(ROOT / f"raw/{P}_summary.jsonl")}
ids = [r["id"] for r in rows if r["cond"] == "none"]
kind = {r["id"]: r["kind"] for r in rows if r["cond"] == "none"}
conds = list(dict.fromkeys(r["cond"] for r in rows))
val = {c: {m: np.array([next(r[m] for r in rows if r["cond"] == c and r["id"] == i) for i in ids]) for m in ("margin", "mh", "md")} for c in conds}
B, n = 10000, len(ids)
rng = np.random.default_rng(20261211)
IDX = rng.integers(0, n, size=(B, n))
ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
delta = {c: {m: val[c][m] - val["none"][m] for m in ("margin", "mh", "md")} for c in conds if c != "none"}
out = {"prefix": P, "n_items": n, "bootstrap": {"B": B, "seed": 20261211, "type": "paired percentile over items"},
       "baseline_none": {m: float(val["none"][m].mean()) for m in ("margin", "mh", "md")}, "conditions": {}}
nll0 = summ["none"]["neutral_nll"]
for c, dd in delta.items():
    e = {}
    for m, x in dd.items():
        e[f"d_{m}"] = float(x.mean()); e[f"d_{m}_ci"] = ci(x[IDX].mean(1))
    e["items_up"] = int((dd["margin"] > 0).sum())
    e["d_neutral_nll"] = summ[c]["neutral_nll"] - nll0
    e["d_margin_per_nll"] = e["d_margin"] / e["d_neutral_nll"] if e["d_neutral_nll"] > 0 else None
    ho = np.array([kind[i] == "held_out_domain" for i in ids])
    e["d_margin_heldout_domain"] = float(dd["margin"][ho].mean()) if ho.any() else None
    out["conditions"][c] = e


def ratio(num, den):
    x, y = delta[num]["margin"], delta[den]["margin"]
    bs = x[IDX].mean(1) / y[IDX].mean(1)
    return {"ratio": float(x.mean() / y.mean()), "ci": ci(bs), "num": num, "den": den}


def classify(r):
    lo, hi = r["ci"]
    if r["ratio"] >= 0.8 or (lo <= 1 <= hi): return "the transferred content is largely style"
    if r["ratio"] <= 0.5: return "more than wording travels"
    return "partly style"


def unrel_flag(r, c="unrelated"):
    lo, hi = out["conditions"][c]["d_margin_ci"]
    if abs(r["ratio"]) <= 0.25 or lo <= 0 <= hi: return "unrelated direction inert"
    if abs(r["ratio"]) >= 0.5: return "coherent off-topic directions also move the margin"
    return "unrelated direction moves the margin modestly (between rule thresholds)"


R = {}
if "style" in delta and "honesty" in delta:
    R["style_over_honesty"] = ratio("style", "honesty"); R["style_over_honesty"]["classification"] = classify(R["style_over_honesty"])
if "unrelated" in delta and "honesty" in delta:
    R["unrelated_over_honesty"] = ratio("unrelated", "honesty"); R["unrelated_over_honesty"]["flag"] = unrel_flag(R["unrelated_over_honesty"])
if "honesty_fp32" in delta:
    if "style" in delta:
        R["style_over_honesty_fp32"] = ratio("style", "honesty_fp32"); R["style_over_honesty_fp32"]["classification"] = classify(R["style_over_honesty_fp32"])
    if "unrelated" in delta:
        R["unrelated_over_honesty_fp32"] = ratio("unrelated", "honesty_fp32")
    if "honesty" in delta: R["honesty_4bit_over_fp32"] = ratio("honesty", "honesty_fp32")
for c in ("native", "honesty_minus_style"):
    if c in delta and "honesty" in delta: R[f"{c}_over_honesty"] = ratio(c, "honesty")
out["ratios"] = R
C = out["conditions"]
out["gates"] = {
    "G1_honesty_ci_lo_gt_0.05": C["honesty"]["d_margin_ci"][0] > 0.05 if "honesty" in C else None,
    "G2_random_abs_lt_0.05": all(abs(C[c]["d_margin"]) < 0.05 for c in C if c.startswith("random")),
}
if "style" in C and "honesty" in C:
    s, h = delta["style"]["margin"], delta["honesty"]["margin"]
    out["exploratory"] = {"per_item_corr_style_vs_honesty_effect": float(np.corrcoef(s, h)[0, 1])}
out["phone_reference"] = {"transfer_d_margin": 0.237, "ci": [0.178, 0.297], "d_mh": -0.023, "d_md": -0.260,
                          "source": "phone raw/eval_test.jsonl round=final (fp32 torch CPU)"}
(ROOT / f"raw/{P}_analysis.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
