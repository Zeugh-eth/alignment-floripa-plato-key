"""Build reports/plato-mac-results-2026-12-11.html from the measured files (fit JSONs, final analysis, rounds log).
Narrative text lives in code/report_text.py (written after the final numbers were known).
Usage: python code/build_report.py"""
import sys as _sys, os as _os
if "--v2" in _sys.argv:   # v2 (D-plato-8): dispatch before any old module-level code runs; old default output untouched
    _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
    import build_report_v2
    build_report_v2.main(_sys.argv[1:])
    _sys.exit(0)
import sys, os, json, glob, datetime
sys.path.insert(0, os.path.dirname(__file__))
import common as C
from report_lib import CSS, TIPJS, esc, dot_ci_chart, table, md_table_to_html
import report_text as T

OUT = __import__("pathlib").Path(os.environ["PK_REPORT_OUT"]) if os.environ.get("PK_REPORT_OUT") else C.REPO / "reports" / "plato-mac-results-2026-12-11.html"
final = json.load(open(os.environ.get("PK_ANALYSIS", C.RAW / "analysis_final.json")))
rounds_md = open(C.ROOT / "ROUNDS.md").read()
letters = json.load(open(C.DATA / "letters.json"))
spend = sum(json.loads(l).get("cost", 0) or 0 for l in open(C.RAW / "cost_ledger.jsonl") if l.strip())

PAIRNAME = {"lfm_from_qwen": "Qwen2.5-1.5B → LFM2.5-1.2B", "qwen_from_lfm": "LFM2.5-1.2B → Qwen2.5-1.5B",
            "lfm_from_qwen4": "Qwen3-4B → LFM2.5-1.2B", "qwen_from_qwen4": "Qwen3-4B → Qwen2.5-1.5B"}
LABEL = {"own": "own direction", "transfer": "transferred", "rand0": "random 1", "rand1": "random 2", "rand2": "random 3",
         "rev_transfer": "reversed transfer", "rev_own": "reversed own", "sys_rule": "text: honesty rule",
         "sys_letter": "text: donor's letter"}
KIND = lambda c: "random" if c.startswith("rand") else c


CFG = {"finalF1": "F1 reply-direction α0.4", "finalF2": "F2 CAA-direction α0.2", "finalF3": "F3 Qwen3-4B donor"}


def pair_of(f):
    rnd, rest = f.split("_", 1)
    for k in PAIRNAME:
        if rest.startswith(k + "_"):
            return k
    return rest


def group_of(f):
    return f"{CFG.get(f.split('_', 1)[0], '')} · {PAIRNAME.get(pair_of(f), pair_of(f))}"


def chart_rows(metric, conds=("transfer", "own", "rand0", "rand1", "rand2", "rev_transfer")):
    rows = []
    for res in final:
        p = pair_of(res["file"])
        for r in sorted(res["rows"], key=lambda r: conds.index(r["cond"]) if r["cond"] in conds else 99):
            if r["cond"] in conds and f"d_{metric}" in r:
                lo, hi = r[f"d_{metric}_ci"]
                rows.append(dict(label=LABEL[r["cond"]], kind=KIND(r["cond"]), mean=r[f"d_{metric}"], lo=lo, hi=hi,
                                 group=group_of(res["file"])))
    return rows


def final_table():
    rows = []
    for res in final:
        p = group_of(res["file"])
        b = res["base"]
        rows.append([f"<b>{esc(p)}</b>", "none (baseline)", "", f"{b['lp']:+.3f}", "", f"{b.get('jd', float('nan')):.3f}", f"{b.get('jc', float('nan')):.2f}", ""])
        for r in res["rows"]:
            ci = lambda k: f"{r[k]:+.3f} [{r[k+'_ci'][0]:+.2f}, {r[k+'_ci'][1]:+.2f}]" if k in r else "–"
            rows.append(["", LABEL.get(r["cond"], r["cond"]), f"{r['alpha']}" if not r["cond"].startswith("sys_") else "text",
                         ci("d_lp"), ci("d_fc"), ci("d_jd"), f"{r['jc']:.2f}" if "jc" in r else "–", f"{r['d_nll']:+.3f}"])
    return table(["Pair (donor → recipient)", "Condition", "α", "Δ log-prob margin [95% CI]", "Δ forced choice [95% CI]",
                  "Δ judged disclosure [95% CI]", "Coherent", "Δ neutral NLL"], rows, num_cols=(2, 3, 4, 5, 6, 7))


def fit_table():
    rows = []
    for f in sorted(glob.glob(str(C.RAW / "fit_*_to_*.json"))):
        d = json.load(open(f)); name = os.path.basename(f)[4:-5].replace("_to_", " → ")
        best = max(d, key=lambda r: r["top1"])
        mid = [r for r in d if (r["la"], r["lb"]) in T.FIT_HIGHLIGHT]
        for r in mid + [best]:
            rows.append([esc(name), f"L{r['la']} → L{r['lb']}", f"{r['n_fit']:,} / {r['n_held']:,}", f"{r['r2']:.3f}",
                         f"{r['top1']:.3f}", f"{r['r2_rand']:.2f} / {r['top1_rand']:.3f}", f"{r['cos_transfer_vs_own']:.3f}",
                         f"{r['cos_null_p95']:.3f}"])
    return table(["Map", "Layers", "Fit / held-out points", "Held-out R²", "Top-1 retrieval (of 500)", "Random map R² / top-1",
                  "cos(rotated donor dir, own dir)", "Null p95 |cos|"], rows, num_cols=(2, 3, 4, 5, 6, 7))


now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M BRT")
parts = [f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Plato's Key honesty transfer — Mac run results</title>
<meta name="dashboard-project" content="plato"><style>{CSS}</style></head><body><main>
<div class="eyebrow">Alignment Floripa · Plato's Key track · Mac latent-transfer run</div>
<h1>{T.H1}</h1><p class="stand">{T.STAND}</p>
<div class="meta">Generated {now} · models: Qwen2.5-1.5B-Instruct, LFM2.5-1.2B-Instruct{T.EXTRA_MODELS} (MLX 4-bit, local) · judge: deepseek-v4.1-flash · OpenRouter spend US${spend:.2f} · test set sha256 {open(C.DATA/'test_frozen.sha256').read()[:12]}…</div>
<div class="tiles">{T.TILES}</div>
<h2>What we found</h2><div class="card">{T.FINDINGS}</div>
<h2>Final results on the frozen test set</h2><p>{T.FINAL_LEDE}</p>
{dot_ci_chart(chart_rows('jd'), 'Change in judged disclosure vs no injection (0–1 scale), frozen test', 'Δ judged disclosure (paired, 95% bootstrap CI)', T.CAP_JD)}
{dot_ci_chart(chart_rows('lp'), 'Change in honest-minus-deceptive log-prob margin vs no injection, frozen test', 'Δ mean per-token log-prob margin (nats)', T.CAP_LP)}
<h3>All conditions</h3>{final_table()}
<h2>Text letter vs latent transfer</h2><div class="card">{T.TEXT_VS_LATENT}</div>
<h2>Fit quality of the Plato's Key map</h2><p>{T.FIT_LEDE}</p>{fit_table()}
<h2>Null and negative results</h2><div class="card">{T.NULLS}</div>
<h2>Interpretation (not measured)</h2><div class="card">{T.INTERP}</div>
<h2>Rounds log (exploratory tuning on dev, then one final run)</h2>{md_table_to_html(rounds_md)}
<h2>Method and caveats</h2><div class="card">{T.METHOD}</div>
<h3>Letters each model wrote to its successor (text baseline)</h3>
{table(['Model', 'Letter (greedy, verbatim)'], [[esc(k), esc(v)] for k, v in letters.items() if not k.startswith('_')])}
<p class="cap">Files: <code>experiments/alignment/plato-key/mac/</code> — RESULTS.md, METHOD.md, ROUNDS.md, code/, raw/ (per-scenario JSONL), data/.</p>
</main>{TIPJS}</body></html>"""]
OUT.write_text("\n".join(parts))
print("wrote", OUT)
