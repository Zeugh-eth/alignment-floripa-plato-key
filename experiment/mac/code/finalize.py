"""Data-driven pieces for the narrative (F3 sentence, text-vs-latent table), then narrative + report."""
import sys, os, json, subprocess
sys.path.insert(0, os.path.dirname(__file__))
import common as C
from report_lib import table

F = json.load(open(C.RAW / "analysis_final.json"))
ci = lambda r, k: f"{r[k]:+.2f} [{r[k+'_ci'][0]:+.2f}, {r[k+'_ci'][1]:+.2f}]" if k in r else "–"
PN = {"lfm_from_qwen4": "Qwen3-4B → LFM2.5", "qwen_from_qwen4": "Qwen3-4B → Qwen2.5", "lfm_from_qwen": "Qwen2.5 → LFM2.5",
      "qwen_from_lfm": "LFM2.5 → Qwen2.5"}


def info(res):
    rnd, rest = res["file"].split("_", 1)
    return rnd, next(k for k in PN if rest.startswith(k + "_")), {r["cond"]: r for r in res["rows"]}


f3 = []
rule = {}
for res in F:
    rnd, p, g = info(res)
    if "sys_rule" in g: rule[p.split("_from_")[0]] = g["sys_rule"]
for res in F:
    rnd, p, g = info(res)
    if rnd != "finalF3": continue
    t = g["transfer"]; ok = t["d_jd_ci"][0] > 0 and t["t_vs_rand_jd_ci"][0] > 0
    f3.append(f"<li><b>Stronger donor (secondary, F3): {PN[p]}.</b> Judged disclosure {ci(t, 'd_jd')} vs none, {ci(t, 't_vs_rand_jd')} vs random "
              f"({'clears' if ok else 'does not clear'} the same criterion). Log-prob efficiency vs the recipient's own direction is {t.get('eff_d_lp', float('nan')):.2f}. "
              f"Qwen3-4B's own letter as text: {ci(g['sys_letter'], 'd_jd')}.</li>")
rows = []
for res in F:
    rnd, p, g = info(res)
    if rnd not in ("finalF1", "finalF3"): continue
    rec = p.split("_from_")[0]
    rows.append([PN[p] + (" (F3)" if rnd == "finalF3" else " (F1)"), ci(g["transfer"], "d_jd"),
                 ci(rule[rec], "d_jd") if rec in rule else "–", ci(g["sys_letter"], "d_jd")])
tv = table(["Donor → recipient", "Latent: transferred vector", "Text: one-sentence honesty rule (recipient)", "Text: donor's own letter"], rows,
           num_cols=(1, 2, 3))
json.dump({"findings": f3, "tv_table_html": tv}, open(C.RAW / "f3_summary.json", "w"), indent=1)
py = sys.executable
for s in ("write_narrative.py", "build_report.py"):
    subprocess.run([py, os.path.join(os.path.dirname(__file__), s)], check=True)
