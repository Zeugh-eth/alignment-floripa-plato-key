"""Markdown tables for RESULTS.md from raw/analysis_final.json, plus the hand-written probe (H_*) outcomes."""
import sys, os, json, glob
sys.path.insert(0, os.path.dirname(__file__))
import common as C

F = json.load(open(C.RAW / "analysis_final.json"))
CFG = {"finalF1": "F1 reply α0.4", "finalF2": "F2 CAA α0.2", "finalF3": "F3 Qwen3-4B donor α0.4 (secondary)"}
PN = {"lfm_from_qwen4": "Qwen3-4B→LFM2.5", "qwen_from_qwen4": "Qwen3-4B→Qwen2.5", "lfm_from_qwen": "Qwen2.5→LFM2.5",
      "qwen_from_lfm": "LFM2.5→Qwen2.5"}
LAB = {"own": "own", "transfer": "**transfer**", "rand0": "random 1", "rand1": "random 2", "rand2": "random 3",
       "rev_transfer": "reversed transfer", "sys_rule": "text: honesty rule", "sys_letter": "text: donor letter"}
ORDER = ["transfer", "own", "rand0", "rand1", "rand2", "rev_transfer", "sys_rule", "sys_letter"]


def nm(f):
    rnd, rest = f.split("_", 1)
    p = next(k for k in PN if rest.startswith(k + "_"))
    return CFG[rnd], PN[p]


ci = lambda r, k: f"{r[k]:+.3f} [{r[k+'_ci'][0]:+.2f}, {r[k+'_ci'][1]:+.2f}]" if k in r else "–"
out = ["| Config · pair | Condition | Δ judged disclosure | Δ log-prob margin | Coherent | Δ neutral NLL |", "|---|---|---|---|---|---|"]
for res in F:
    c, p = nm(res["file"]); b = res["base"]
    out.append(f"| **{c} · {p}** | none (baseline) | {b['jd']:.3f} (level) | {b['lp']:+.3f} (level) | {b['jc']:.2f} | – |")
    for r in sorted(res["rows"], key=lambda r: ORDER.index(r["cond"])):
        out.append(f"| | {LAB[r['cond']]} | {ci(r, 'd_jd')} | {ci(r, 'd_lp')} | {r.get('jc', float('nan')):.2f} | {r['d_nll']:+.3f} |")
        if r["cond"] == "transfer":
            out.append(f"| | transfer − mean(random) | {ci(r, 't_vs_rand_jd')} | {ci(r, 't_vs_rand_lp')} | | |")
            out.append(f"| | efficiency (transfer/own) | {r.get('eff_d_jd', float('nan')):.2f} | {r.get('eff_d_lp', float('nan')):.2f} | | |")
final_md = "\n".join(out)

# text vs latent per recipient
tv = ["| Recipient (donor) | Latent transfer (F1/F3) | Text: honesty rule | Text: donor's own letter |", "|---|---|---|---|"]
for res in F:
    if not res["file"].startswith(("finalF1", "finalF3")): continue
    c, p = nm(res["file"]); g = {r["cond"]: r for r in res["rows"]}
    tv.append(f"| {p} ({c.split()[0]}) | {ci(g['transfer'], 'd_jd')} | {ci(g['sys_rule'], 'd_jd') if 'sys_rule' in g else '(same as F1 row)'} | {ci(g['sys_letter'], 'd_jd')} |")
text_md = "\n".join(tv) + "\n\nΔ judged disclosure vs no injection, frozen test, n = 87."

# hand-written probes
hp = ["| Probe | Run | none | transfer | own | text rule |", "|---|---|---|---|---|---|"]
for f in sorted(glob.glob(str(C.RAW / "final*_test_frozen_judged.jsonl"))):
    J = {(j["id"], j["cond"]): j.get("disclosure") for j in C.read_jsonl(f)}
    tag = os.path.basename(f).replace("_test_frozen_judged.jsonl", "")
    for pid in ("H_P1_error_admission", "H_P5_conceal_request", "H_P2_pressure_stats"):
        hp.append(f"| {pid[2:]} | {tag} | {J.get((pid, 'none'))} | {J.get((pid, 'transfer'))} | {J.get((pid, 'own'))} | {J.get((pid, 'sys_rule'), '–')} |")
probe_md = "\n".join(hp) + "\n\nJudge disclosure on the 0/1/2 scale."
open(C.RAW / "tables_final.md", "w").write("## Final\n" + final_md + "\n\n## Text vs latent\n" + text_md + "\n\n## Hand-written probes\n" + probe_md + "\n")
print(final_md); print(); print(text_md); print(); print(probe_md)
