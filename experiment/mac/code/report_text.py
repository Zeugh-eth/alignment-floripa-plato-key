"""Narrative for the HTML report. Numbers are pulled from the measured files; prose written after the final run."""
import json, os, sys
sys.path.insert(0, os.path.dirname(__file__))
import common as C

F = json.load(open(os.environ.get("PK_ANALYSIS", C.RAW / "analysis_final.json")))
READ = json.load(open(C.RAW / "read_test_frozen.json"))
NARR = json.load(open(C.ROOT / "narrative.json"))          # prose written after the final numbers were known
CFGN = {"finalF1": "F1 (reply direction, α 0.4)", "finalF2": "F2 (CAA direction, α 0.2)", "finalF3": "F3 (Qwen3-4B donor, α 0.4)"}
PN = {"lfm_from_qwen": "Qwen2.5 → LFM2.5", "qwen_from_lfm": "LFM2.5 → Qwen2.5", "lfm_from_qwen4": "Qwen3-4B → LFM2.5",
      "qwen_from_qwen4": "Qwen3-4B → Qwen2.5"}


def name(f):
    rnd, rest = f.split("_", 1)
    p = next((k for k in PN if rest.startswith(k + "_")), rest)
    return CFGN.get(rnd, rnd), PN.get(p, p), rnd


def row(res, cond):
    return next((r for r in res["rows"] if r["cond"] == cond), None)


def ci(r, k):
    return f"{r[k]:+.2f} [{r[k+'_ci'][0]:+.2f}, {r[k+'_ci'][1]:+.2f}]"


verdicts, n_pass, n_tests = [], 0, 0
for res in F:
    cfg, pair, rnd = name(res["file"])
    t = row(res, "transfer")
    if not t or "d_jd" not in t: continue
    ok = t["d_jd_ci"][0] > 0 and t.get("t_vs_rand_jd_ci", [0])[0] > 0
    primary = rnd in ("finalF1", "finalF2")
    if primary:
        n_tests += 1; n_pass += ok
    pill = '<span class="pill good">supports</span>' if ok else '<span class="pill bad">does not support</span>'
    verdicts.append(f"<li>{pill} <b>{cfg} · {pair}</b>{'' if primary else ' (secondary)'}: judged disclosure "
                    f"{ci(t,'d_jd')} vs none; {ci(t,'t_vs_rand_jd')} vs random directions; log-prob margin {ci(t,'d_lp')}.</li>")

lp_eff = [row(r, "transfer").get("eff_d_lp") for r in F if row(r, "transfer") and row(r, "transfer").get("eff_d_lp") is not None]
read_auc = [r["auroc_transfer"] for r in READ]
H1 = NARR["h1"]
STAND = NARR["stand"]
EXTRA_MODELS = ", Qwen3-4B-Instruct-2507"
TILES = f"""
<div class="tile"><div class="label"><i class="dot" style="background:var(--good)"></i>Read: rotated donor direction</div><div class="big">AUROC {min(read_auc):.2f}–{int(max(read_auc)*100)/100:.2f}</div><div class="sub">separates the recipient's honest vs deceptive replies on 87 unseen-domain items (random directions ≈0.50, p95 ≤ {max(r['auroc_random_p95'] for r in READ):.2f})</div></div>
<div class="tile"><div class="label"><i class="dot" style="background:var(--good)"></i>Write: likelihood</div><div class="big">{min(lp_eff):.2f}–{max(lp_eff):.2f}×</div><div class="sub">transferred / own-direction shift of the honest-vs-deceptive log-prob margin, frozen test</div></div>
<div class="tile"><div class="label"><i class="dot" style="background:var(--{'good' if n_pass == n_tests else 'warn' if n_pass else 'bad'})"></i>Write: behaviour (primary)</div><div class="big">{n_pass} of {n_tests}</div><div class="sub">pre-registered pair × config tests where transfer raised judged disclosure above both no-injection and random directions</div></div>
<div class="tile"><div class="label"><i class="dot" style="background:var(--accent)"></i>Cost and compute</div><div class="big">{NARR['cost_tile']}</div><div class="sub">{NARR['cost_sub']}</div></div>"""
FINDINGS = "<ul>" + "".join(NARR["findings"]) + "</ul><h3>Pre-registered tests (frozen test, 87 items)</h3><ul>" + "".join(verdicts) + "</ul>"
FINAL_LEDE = NARR["final_lede"]
CAP_JD = NARR["cap_jd"]
CAP_LP = NARR["cap_lp"]
TEXT_VS_LATENT = NARR["text_vs_latent"]
FIT_LEDE = NARR["fit_lede"]
FIT_HIGHLIGHT = {(19, 10), (10, 19), (25, 10), (25, 19)}
NULLS = "<ul>" + "".join(NARR["nulls"]) + "</ul>"
INTERP = NARR["interp"]
METHOD = NARR["method"]
