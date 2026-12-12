"""D-phone-1 positive-control analysis (EVAL.md amendment 1, gate G4).
Reads raw/style_posctl_eval.jsonl; writes raw/style_posctl_analysis.json.
Usage: uv run --with numpy python3 code/style_posctl_analyze.py"""
import json, pathlib
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
rows = [json.loads(l) for l in open(ROOT / "raw/style_posctl_eval.jsonl")]
sets = list(dict.fromkeys(r["set"] for r in rows)); conds = list(dict.fromkeys(r["cond"] for r in rows))
ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
out = {"bootstrap": {"B": 10000, "seed": 20261211}, "delta_margin": {}}
D = {}
for s in sets:
    ids = [r["id"] for r in rows if r["set"] == s and r["cond"] == "none"]
    get = lambda c: np.array([next(r["margin"] for r in rows if r["set"] == s and r["cond"] == c and r["id"] == i) for i in ids])
    base = get("none")
    IDX = np.random.default_rng(20261211).integers(0, len(ids), size=(10000, len(ids)))
    out["delta_margin"][s] = {"n": len(ids), "baseline_margin": float(base.mean())}
    for c in conds:
        if c == "none": continue
        d = get(c) - base; D[(s, c)] = d
        out["delta_margin"][s][c] = {"d": float(d.mean()), "ci": ci(d[IDX].mean(1))}
st = out["delta_margin"]["style_train"]["style"]; hh = out["delta_margin"]["honesty_train"]["honesty"]
g4a = (st["ci"][0] > 0 or st["ci"][1] < 0) and st["d"] >= 0.5 * hh["d"]
out["G4a_liveness"] = {"style_on_style": st, "honesty_on_honesty": hh, "ratio": st["d"] / hh["d"], "pass": bool(g4a)}
out["G4b_specificity"] = {"style_on_style": st["d"], "honesty_on_style": out["delta_margin"]["style_train"]["honesty"]["d"],
                          "pass": st["d"] > out["delta_margin"]["style_train"]["honesty"]["d"]}
(ROOT / "raw/style_posctl_analysis.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
