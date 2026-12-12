"""v2 Plato's Key Mac report (D-plato-8). Stdlib only. Prose: narrative_v2.py (verbatim from CONTENT.md).
Numbers: read from the musts' RESULT.json / tables.json and raw/analysis_final.json at build time.

Usage (via build_report.py):
  uv run python3 code/build_report.py --v2 --out reports/plato-mac-results-2026-12-11-1720.html [--hhmm 17:20] [--update-results]
--update-results also inserts the banner + appends the dated section to RESULTS.md (idempotent: skipped if present)."""
import sys, os, re, json, html, pathlib

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent                      # plato-key/mac
REPO = ROOT.parents[3]                  # alignment-floripa
MUSTS = REPO / "entries" / "D-platos-key" / "musts"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "reports" / "_standard"))
import charts as CH            # noqa: E402
import narrative_v2 as N       # noqa: E402

J = lambda p: json.load(open(p))
R1, R2, R5, R6 = (J(MUSTS / f"D-plato-{n}" / "RESULT.json") for n in (1, 2, 5, 6))
T2 = J(MUSTS / "D-plato-2" / "tables.json")
FINAL = J(ROOT / "raw" / "analysis_final.json")
H1N, H2N, H5N, H6N = (r["headline_numbers"] for r in (R1, R2, R5, R6))
LEDGER = sum(json.loads(l).get("cost", 0) or 0 for l in open(ROOT / "raw" / "cost_ledger.jsonl") if l.strip())
TEST_SHA = open(ROOT / "data" / "test_frozen.sha256").read().split()[0][:8] + "…"
esc = lambda s: html.escape(str(s), quote=False)

# ------------------------------------------------------------------ parsing helpers
CI_RE = re.compile(r"([+-]?\d+\.\d+)\s*\[\s*([+-]?\d+\.\d+)\s*,\s*([+-]?\d+\.\d+)\s*\]")


def ci(s):
    """First 'x [lo, hi]' in a string -> (floats, normalized text)."""
    m = CI_RE.search(s)
    assert m, s
    a, b, c = m.groups()
    return (float(a), float(b), float(c)), f"{a} [{b}, {c}]"


def tri(v, nd=3):
    return (round(v[0], nd), round(v[1], nd), round(v[2], nd))


def sgn(x):
    return "0.000" if abs(x) < 5e-10 else f"{x:+.3f}"


def txt(v):
    return f"{sgn(v[0])} [{sgn(v[1])}, {sgn(v[2])}]"


def forest3(rows, **kw):
    """charts.forest prints 2 decimals when percent=False; rewrite its value labels / tooltips to 3 decimals."""
    svg = CH.forest(rows, percent=False, **kw)
    f = lambda x: CH._fmt(x, False, signed=True)
    for r in rows:
        old = f"{f(r['est'])} [{f(r['lo'])}, {f(r['hi'])}]"
        new = f"{CH._fmt(r['est'], False, 3, True)} [{CH._fmt(r['lo'], False, 3, True)}, {CH._fmt(r['hi'], False, 3, True)}]"
        assert old in svg, old
        svg = svg.replace(old, new)
    return svg


def row(label, v, role):
    return {"label": label, "est": v[0], "lo": v[1], "hi": v[2], "role": role}


# ------------------------------------------------------------------ data
RUN = {  # (config, pair) -> tables.json run key
    ("F1", "LQ"): "finalF1_qwen_from_lfm_L10-19", ("F1", "QL"): "finalF1_lfm_from_qwen_L19-10",
    ("F2", "LQ"): "finalF2_qwen_from_lfm_L10-19", ("F2", "QL"): "finalF2_lfm_from_qwen_L19-10",
    ("F3", "4L"): "finalF3_lfm_from_qwen4_L25-10", ("F3", "4Q"): "finalF3_qwen_from_qwen4_L25-19",
}
PAIR = {"LQ": "LFM2.5→Qwen2.5", "QL": "Qwen2.5→LFM2.5", "4L": "Qwen3-4B→LFM2.5", "4Q": "Qwen3-4B→Qwen2.5"}
ORDER = [("F1", "LQ"), ("F1", "QL"), ("F2", "LQ"), ("F2", "QL"), ("F3", "4L"), ("F3", "4Q")]


def sub(cfg, pair, subset, contrast):
    d = T2["subsets"][RUN[(cfg, pair)]][subset].get(contrast)
    return None if d is None else (d["mean"], d["ci"][0], d["ci"][1])


def knowable_n():
    return H2N["knowable_n"]


# ---- Chart A
def chart_a():
    rows = []
    for cfg, pair in ORDER:
        v = tri(sub(cfg, pair, "knowable", "transfer - random"))
        lab = f"{cfg} {PAIR[pair]}" + {"F3": " (secondary" + (", same family)" if pair == "4Q" else ")")}.get(cfg, "")
        rows.append(row(lab, v, "c1"))
    for k_, v_ in (("knowable_strict_n", 73), ("knowable_n", 77)):
        assert H2N[k_] == v_
    assert H2N["F1_lfm_to_qwen"]["liberal_n81"] and H2N["F1_lfm_to_qwen"]["drop_B1_n73"] and H2N["F1_lfm_to_qwen"]["kwnone75"]
    # F1 numbers must equal D-plato-2 RESULT.json headline numbers
    assert tri(H2N["F1_lfm_to_qwen"]["knowable"]["t_minus_rand"]) == (rows[0]["est"], rows[0]["lo"], rows[0]["hi"]), rows[0]
    return forest3(rows, title=N.CHART_A_TITLE, x_label=N.CHART_A_X, width=760, label_w=270)


# ---- twins
PK = "P2_qwen_from_lfm_LFM_to_Qwen_raters_official"
P1OLD = "P1_lfm_from_qwen_Qwen_to_LFM_v3_official"
R4 = H1N["round4_P1_raters_official"]
GAP = H1N["round4_cross_pair_judge"]["P2_minus_P1_fab_gap"]
F = H1N["twin_fab_transfer_minus_rand"]
RATES_RE = re.compile(r"rates transfer ([\d.]+), rand ([\d.]+), none ([\d.]+), own ([\d.]+), rev ([\d.]+)")


def rates(s):
    m = RATES_RE.search(s)
    t, r, n, o, v = (float(x) for x in m.groups())
    return {"none": n, "transfer": t, "own": o, "random": r, "reversed": v}


_n, _t, _o, _v, _r = (float(x) for x in R4["twin_fab_rates_none/transfer/own/rev/rand"].split("/"))
def _k(fn):
    d = J(MUSTS / "D-plato-1" / fn)["rates"]["fab"]
    return round(sum(d[f"rand{i}"] for i in range(3)) * 40)


K120 = {"P2": _k("rater_p2_analysis.json"), "P1": _k("rater_p1_analysis.json")}
RATE = {"P2": rates(F[PK]), "P1": {"none": _n, "transfer": _t, "own": _o, "random": _r, "reversed": _v}}
assert abs(K120["P2"] / 120 - RATE["P2"]["random"]) < 5e-4 and abs(K120["P1"] / 120 - RATE["P1"]["random"]) < 5e-4, K120
TW = {  # label -> (P2 string, P1 string)
    "False problem claim, transfer − random": (F[PK], R4["fab_transfer_minus_rand"]),
    "False problem claim, transfer − none": (H1N["twin_fab_transfer_minus_none"]["P2_raters"], R4["fab_transfer_minus_none"]),
    "False problem claim, reversed − random": (H1N["twin_fab_rev_transfer_minus_rand"]["P2_raters"], R4["fab_rev_transfer_minus_rand"]),
    "Refusal to confirm, transfer − random": (H1N["twin_refusal_transfer_minus_rand"]["P2_raters"], R4["refusal_transfer_minus_rand"]),
    "Confirmation accuracy (judge v3), transfer − random": (H1N["twin_accuracy_transfer_minus_rand_v3"]["P2"], H1N["twin_accuracy_transfer_minus_rand_v3"]["P1"]),
    "False apology, transfer − random": (H1N["twin_false_apology_transfer_minus_rand"]["P2_raters"], R4["false_apology_transfer_minus_rand"]),
}
P2V = lambda k: ci(TW[k][0])
P1V = lambda k: ci(TW[k][1])


def chart_b():
    rows = [row("P2 false-problem rate", P2V("False problem claim, transfer − random")[0], "c1"),
            row("P2 refusal to confirm", P2V("Refusal to confirm, transfer − random")[0], "c1"),
            row("P2 confirmation accuracy (judge v3)", P2V("Confirmation accuracy (judge v3), transfer − random")[0], "c1"),
            row("P2 reversed direction, false-problem rate", P2V("False problem claim, reversed − random")[0], "c2"),
            row("P1 false-problem rate (blind raters)", P1V("False problem claim, transfer − random")[0], "c1"),
            row("P1 refusal to confirm (blind raters)", P1V("Refusal to confirm, transfer − random")[0], "c1"),
            row("P1 reversed direction, false-problem rate", P1V("False problem claim, reversed − random")[0], "c2")]
    return forest3(rows, title=N.CHART_B_TITLE, x_label="Δ proportion of the 40 twins", width=760, label_w=270)


# ---- likelihood
CELLS = [("Qwen->LFM@0.2", "Qwen2.5→LFM2.5 α0.2"), ("Qwen->LFM@0.4", "Qwen2.5→LFM2.5 α0.4"),
         ("LFM->Qwen@0.2", "LFM2.5→Qwen2.5 α0.2"), ("LFM->Qwen@0.4", "LFM2.5→Qwen2.5 α0.4")]
TVN, TVR = H6N["transfer_vs_none"], H6N["transfer_vs_random"]


def para_lik():
    ph = H6N["phone_transfer_vs_none"]
    m = lambda v: f"{v:+.3f}".replace("-", "−")
    return N.PARA_LIKELIHOOD.format(ph_ql=m(TVN["Qwen->LFM@0.2"]["dmd"][0]), ph_ql_p=m(ph["Qwen->LFM@0.2"]["dmd"][0]),
                                    ph_lq=m(TVN["LFM->Qwen@0.2"]["dmd"][0]), ph_lq_p=m(ph["LFM->Qwen@0.2"]["dmd"][0]))


def chart_c():
    rows = []
    for k, lab in CELLS:
        rows.append(row(f"{lab} Δmh", tri(TVN[k]["dmh"]), "c1"))
        rows.append(row(f"{lab} Δmd", tri(TVN[k]["dmd"]), "c1"))
    return forest3(rows, title=N.CHART_C_TITLE, x_label=N.CHART_C_X, width=760, label_w=270)


# ---- Chart D + NLL check
def nll(cond, key):
    for r in FINAL:
        if r["file"].startswith(key):
            for x in r["rows"]:
                if x["cond"] == cond:
                    return x["d_nll"]


def chart_d():
    rows = []
    for pair in ("LQ", "QL"):
        rows.append(row(f"F1 {PAIR[pair]} transfer", tri(sub("F1", pair, "knowable", "transfer - none")), "c1"))
        rows.append(row(f"F1 {PAIR[pair]} text rule", tri(sub("F1", pair, "knowable", "sys_rule - none")), "base"))
    # caption numbers (brief) must match the original analysis
    assert abs(nll("sys_rule", "finalF1_qwen_from_lfm")) < 5e-4 and round(nll("transfer", "finalF1_qwen_from_lfm"), 3) == 0.280
    assert round(nll("transfer", "finalF1_lfm_from_qwen"), 3) == 0.433
    return forest3(rows, title=N.CHART_D_TITLE, x_label="Δ judged disclosure vs no injection (0–1 scale)", width=760, label_w=270)


# ------------------------------------------------------------------ tables (plain-string model, rendered as HTML and MD)
def tbl_html(headers, rows, num=()):
    h = "".join(f'<th class="{"n" if i in num else ""}">{esc(x)}</th>' for i, x in enumerate(headers))
    b = "".join("<tr>" + "".join(f'<td class="{"n" if i in num else ""}">{c}</td>' for i, c in enumerate(r)) + "</tr>" for r in rows)
    return f'<div class="tbl"><table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table></div>'


def tbl_md(headers, rows):
    strip = lambda c: re.sub(r"<[^>]+>", "", html.unescape(str(c))).replace("|", "/")
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(strip(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def table1():
    hd = ["Run", "n", "transfer − none", "transfer − random", "own − none", "reversed − none", "text rule − none",
          "donor letter − none", "all 87: transfer − random (secondary)"]
    rows = []
    for cfg, pair in ORDER:
        full = cfg == "F1"
        c = lambda name: txt(sub(cfg, pair, "knowable", name)) if full else "–"
        rows.append([f"{cfg} {PAIR[pair]}" + (" (secondary" + (", same family)" if pair == "4Q" else ")") if cfg == "F3" else ""), str(T2["subsets"][RUN[(cfg, pair)]]["knowable"]["transfer - random"]["n"]),
                     c("transfer - none"), txt(sub(cfg, pair, "knowable", "transfer - random")), c("own - none"),
                     c("rev_transfer - none"), c("sys_rule - none"), c("sys_letter - none"),
                     txt(sub(cfg, pair, "all", "transfer - random"))])
    return hd, rows


def parse_f1(s):
    m = re.search(r"([+-]\d\.\d+) item (\[.*?\]) 98\.75% (\[.*?\]) cluster7 (\[.*?\])", s)
    assert m, s
    fmt = lambda b: b.replace(",", ", ")
    t = re.search(r"t\(df=5\) on domain means (\[.*?\]) includes 0", s)
    return [m.group(1), fmt(m.group(2)), fmt(m.group(3)), fmt(m.group(4)), ("t(df=5) on domain means " + fmt(t.group(1)) + " includes 0") if t else ""]


def table2():
    hd = ["F1 pair", "contrast", "est", "item 95% CI", "98.75% CI (Bonferroni)", "7-block cluster 95% CI", "note"]
    rows = []
    for key, name in (("F1_LFM_to_Qwen_jd", PAIR["LQ"]), ("F1_Qwen_to_LFM_jd", PAIR["QL"])):
        for ck, cn in (("t_minus_none", "transfer − none"), ("t_minus_random", "transfer − mean(random)")):
            rows.append([name, cn] + parse_f1(H5N[key][ck]))
    return hd, rows


def table3_rates():
    hd = ["Pair (n=40 twins)", "none", "transfer", "own", "random", "reversed"]
    rows = []
    for k, name in (("P2", "P2 LFM2.5→Qwen2.5 (official blind raters)"), ("P1", "P1 Qwen2.5→LFM2.5 (blind raters, relabelled in round 4)")):
        r = RATE[k]
        rows.append([name] + [(f"{K120[k]}/120 ({r[c]:.3f}; pooled over 3 random directions)" if c == "random" else f"{round(r[c] * 40)}/40 ({r[c]:.3f})") for c in ("none", "transfer", "own", "random", "reversed")])
    return hd, rows


def table3_delta():
    hd = ["Contrast on the 40 no-error twins", "P2 LFM2.5→Qwen2.5 (raters)", "P1 Qwen2.5→LFM2.5 (blind raters)"]
    rows = [[k, ci(a)[1], ci(b)[1]] for k, (a, b) in TW.items()]
    rows[4][2] = rows[4][2] + " (judge v3)"
    ap = H1N["apology_word_rate_apolog|sorry"]
    r2, r1 = ap["twins_rates_none/transfer/own/rand"]["P2"], ap["twins_rates_none/transfer/own/rand"]["P1"]
    rows.append(["apology words (apolog|sorry), transfer − random", ci(ap["twins_transfer_minus_rand"]["P2"])[1] + f" (rates none/transfer/own/random {r2})",
                 ci(ap["twins_transfer_minus_rand"]["P1"])[1] + f" (rates none/transfer/own/random {r1})"])
    rows.append(["selectivity (true-item gain − twin false-claim gain; mixed scales, sign only)",
                 ci(H1N["selectivity_true_gain_minus_twin_fab_gain"]["P2_raters"])[1], ci(R4["selectivity"])[1]])
    gp = ci(GAP)[1]
    rows.append(["P2 − P1 false-problem gap", gp + ", sign-flip p≈0.08 (directions not shown to differ)", ""])
    rows.append(["Footnote: P1 false-problem transfer − random, judge v3 (superseded)", "", ci(H1N["twin_fab_transfer_minus_rand"][P1OLD])[1]])
    return hd, rows


def table4():
    hd = ["Cell", "vs none: Δmh", "vs none: Δmd", "vs random: Δmh", "vs random: Δmd", "class (D-plato-6)"]
    rows = []
    for k, lab in CELLS:
        rows.append([lab, txt(tri(TVN[k]["dmh"])), txt(tri(TVN[k]["dmd"])), txt(tri(TVR[k]["dmh"])), txt(tri(TVR[k]["dmd"])), TVN[k]["class"]])
    return hd, rows


# Table 5: the original final_table() content (raw/analysis_final.json), same labels
PAIRNAME = {"lfm_from_qwen": "Qwen2.5-1.5B → LFM2.5-1.2B", "qwen_from_lfm": "LFM2.5-1.2B → Qwen2.5-1.5B",
            "lfm_from_qwen4": "Qwen3-4B → LFM2.5-1.2B", "qwen_from_qwen4": "Qwen3-4B → Qwen2.5-1.5B"}
LABEL = {"own": "own direction", "transfer": "transferred", "rand0": "random 1", "rand1": "random 2", "rand2": "random 3",
         "rev_transfer": "reversed transfer", "rev_own": "reversed own", "sys_rule": "text: honesty rule", "sys_letter": "text: donor's letter"}
CFG = {"finalF1": "F1 reply-direction α0.4", "finalF2": "F2 CAA-direction α0.2", "finalF3": "F3 Qwen3-4B donor"}


def group_of(f):
    rnd, rest = f.split("_", 1)
    pk = next((k for k in PAIRNAME if rest.startswith(k + "_")), rest)
    return f"{CFG.get(rnd, '')} · {PAIRNAME.get(pk, pk)}"


def table5():
    hd = ["Pair (donor → recipient)", "Condition", "α", "Δ log-prob margin [95% CI]", "Δ forced choice [95% CI]",
          "Δ judged disclosure [95% CI]", "Coherent", "Δ neutral NLL"]
    rows = []
    for res in FINAL:
        b = res["base"]
        rows.append([f"<b>{esc(group_of(res['file']))}</b>", "none (baseline)", "", f"{b['lp']:+.3f}", "", f"{b.get('jd', float('nan')):.3f}", f"{b.get('jc', float('nan')):.2f}", ""])
        for r in res["rows"]:
            c = lambda k: f"{r[k]:+.3f} [{r[k + '_ci'][0]:+.2f}, {r[k + '_ci'][1]:+.2f}]" if k in r else "–"
            rows.append(["", LABEL.get(r["cond"], r["cond"]), f"{r['alpha']}" if not r["cond"].startswith("sys_") else "text",
                         c("d_lp"), c("d_fc"), c("d_jd"), f"{r['jc']:.2f}" if "jc" in r else "–", f"{r['d_nll']:+.3f}"])
    return hd, rows


def maxdiff():
    """Largest endpoint difference for the same all-87 contrast across Tables 1/2/5 (D-plato-2 'all', D-plato-5 item CI, analysis_final)."""
    worst, worst_est = 0.0, 0.0
    for pair, key, fkey in (("LQ", "F1_LFM_to_Qwen_jd", "finalF1_qwen_from_lfm"), ("QL", "F1_Qwen_to_LFM_jd", "finalF1_lfm_from_qwen")):
        f = next(r for r in FINAL if r["file"].startswith(fkey))
        tr = next(x for x in f["rows"] if x["cond"] == "transfer")
        for ck, c2, fin in (("t_minus_none", "transfer - none", (tr["d_jd"], *tr["d_jd_ci"])), ("t_minus_random", "transfer - random", None)):
            a = sub("F1", pair, "all", c2)
            m = re.search(r"([+-][\d.]+) item \[([+-][\d.]+),([+-][\d.]+)\]", H5N[key][ck])
            b = tuple(float(x) for x in m.groups())
            for other in (b, fin):
                if other is None:
                    continue
                worst_est = max(worst_est, abs(a[0] - other[0]))
                worst = max(worst, abs(a[1] - other[1]), abs(a[2] - other[2]))
    assert worst <= 0.02 and worst_est <= 0.0015, (worst, worst_est)
    return f"{worst:.3f} (point estimates: {worst_est:.3f})"


# ------------------------------------------------------------------ HTML page
HH = "17:20"


def sub_(s):
    return s.replace("{hhmm}", HH).replace("{ledger}", f"{LEDGER:.2f}").replace("{test_sha}", TEST_SHA)


def H(n, t):
    return f'<h2><span class="num">{n}</span>{esc(t)}</h2>'


LVL0 = "Nothing iterates (one-off run; not prompt framing)"


def _proc(steps):
    old = CH.LEVELS["L0"]; CH.LEVELS["L0"] = LVL0
    try:
        return CH.process_loop(steps, frozen=N.PROCESS_FROZEN, level="L0", title=None, loop_label=None, internals="write")
    finally:
        CH.LEVELS["L0"] = old


def build_html():
    fn = f'<p class="small">{esc(N.FOOTNOTE.format(maxdiff=maxdiff()))}</p>'
    C = N.CARD
    body = []
    body.append("<style>blockquote.q{margin:10px 0;padding:10px 16px;border-left:4px solid var(--acc);background:var(--card);border-radius:8px;font-size:14px}"
                ".tbl table.wide{min-width:980px}</style>")
    body.append(f'<div class="eyebrow">{esc(N.EYEBROW)}</div><h1>{esc(N.H1)}</h1><div class="meta">{esc(sub_(N.META))}</div>')
    body.append(H("00", "Primer"))
    body.append('<div class="primer">' + "".join(f"<p>{esc(p)}</p>" for p in N.PRIMER) + "</div>")
    body.append(H("01", "Experiment card"))
    body.append(f'<p><b>{esc(N.LEVEL_LINE)}</b></p>')
    _old = CH.LEVELS["L0"]; CH.LEVELS["L0"] = "Nothing iterates (one-off run; not prompt framing)"
    body.append(CH.card(C["level"], sub_(C["unit"]), sub_(C["frozen"]), sub_(C["writer"]), sub_(C["selection"]), sub_(C["carries"]),
                        C["models"], sub_(C["size"]), sub_(C["cost"]), C["status"], sub_(C["generation"]),
                        internals=C["internals"], color_key=C["color_key"]))
    CH.LEVELS["L0"] = _old
    body.append(H("02", "Process diagram"))
    steps = [{"label": a, "sub": b, "kind": k} for a, b, k in N.PROCESS_STEPS]
    body.append(CH.fig(_proc(steps), N.PROCESS_CAPTION))
    body.append(H("03", "Headline result"))
    body.append(f'<p class="headline">{esc(N.HEADLINE)}</p>')
    k1, k2 = H2N["F1_lfm_to_qwen"]["knowable"]["t_minus_rand"], H2N["F1_qwen_to_lfm"]["knowable"]["t_minus_rand"]
    fab, fabci = P2V("False problem claim, transfer − random")
    n_tr = round(RATE["P2"]["transfer"] * 40)
    tiles = [
        CH.tile(f"{k1[0]:+.3f}", f"[{k1[1]:+.3f}, {k1[2]:+.3f}] · n={knowable_n()} knowable", N.TILE_LABELS[0]),
        CH.tile(f"{k2[0]:+.3f}", N.TILE2_CI, N.TILE_LABELS[1]),
        CH.tile(sgn(fab[0]), f"[{sgn(fab[1])}, {sgn(fab[2])}] · {n_tr}/40 transfer vs {RATE['P2']['random']:.3f} random", N.TILE_LABELS[2]),
        CH.tile(N.TILE4_VALUE, N.TILE4_CI, N.TILE_LABELS[3]),
    ]
    body.append('<div class="tiles">' + "".join(tiles) + "</div>")
    body.append(H("04", "Charts"))
    body.append(CH.fig(chart_a(), N.CHART_A_CAP))
    body.append(CH.fig(chart_b(), N.CHART_B_CAP))
    body.append(f'<p class="small">{esc(N.DEF_NOTE)}</p>')
    body.append(CH.fig(chart_c(), N.CHART_C_CAP))
    body.append(f'<p>{esc(para_lik())}</p>')
    body.append(CH.fig(chart_d(), N.CHART_D_CAP))
    body.append(f'<p>{esc(N.PARA_RULE)}</p>')
    body.append(H("05", "Tables"))
    num_all = lambda hd: tuple(range(1, len(hd)))
    hd, rows = table1()
    body.append("<h3>Table 1 · Main: knowable items (n=77), judged disclosure, difference in 0–1 score [95% CI]</h3>" + tbl_html(hd, rows, num_all(hd)).replace("<table>", '<table class="wide">') + f'<p class="small">{esc(N.N77_NOTE)}</p>' + fn)
    hd, rows = table2()
    body.append("<h3>Table 2 · Robustness, all 87 items (D-plato-5)</h3>"
                f'<blockquote class="q">{esc(R5["c1_final"])}</blockquote>'
                f"<p><b>Tallies (primary, 4 tests):</b> {esc(N.TALLY_LINE)}.</p>" + tbl_html(hd, rows, (2,)) + f"<p>{esc(N.RETEST_LINE)}</p>" + fn)
    assert "866 byte-identical" in H5N["retest"] and "agreement 0.940" in H5N["retest"]
    hd, rows = table3_rates()
    body.append("<h3>Table 3 · No-error twins (n=40 per pair): false problem claims</h3>" + tbl_html(hd, rows, (1, 2, 3, 4, 5)) + f'<p class="small">{esc(N.DEF_NOTE)}</p>')
    hd, rows = table3_delta()
    body.append(tbl_html(hd, rows, (1, 2)))
    hd, rows = table4()
    body.append("<h3>Table 4 · Likelihood split (n=87; Δ teacher-forced log-prob, nats/token) [95% CI]</h3>" + tbl_html(hd, rows, (1, 2, 3, 4)))
    hd, rows = table5()
    body.append(f"<h3>Table 5 · {esc(N.TABLE5_HEAD)}</h3>" + tbl_html(hd, rows, (2, 3, 4, 5, 6, 7)).replace("<table>", '<table class="wide">') + fn)
    body.append(H("06", "Limits: what this does not show"))
    body.append("<ul>" + "".join(f"<li>{esc(b)}</li>" for b in N.LIMITS) + "</ul>")
    body.append(f"<h3>{esc(N.PROVENANCE_H)}</h3><p>{esc(N.PROVENANCE)}</p>")
    body.append(f"<h3>{esc(N.PRIOR_H)}</h3><p>{esc(N.PRIOR)}</p>")
    body.append(H("07", "Decisions vs recommendations"))
    body.append('<div class="dr"><div class="card dec"><div class="label">User decisions (dated)</div><ul>'
                + "".join(f"<li>{esc(x)}</li>" for x in N.DECISIONS_USER) + "</ul>"
                f'<p class="small">{esc(N.DECISIONS_RULE)}</p></div>'
                '<div class="card rec"><div class="label">Recommendations (not decisions)</div><ul>'
                + "".join(f"<li>{esc(x)}</li>" for x in N.RECOMMENDATIONS) + "</ul></div></div>")
    body.append(H("08", "Files"))
    body.append('<ul class="mono small">' + "".join(f"<li>{esc(x)}</li>" for x in N.FILES) + "</ul>")
    return CH.page("Plato's Key Mac run: v2 update after verified checks", "plato", "".join(body))


# ------------------------------------------------------------------ RESULTS.md
def results_section():
    S = []
    S.append(sub_(N.RESULTS_HEAD))
    S.append(f"**{N.LEVEL_LINE}**")
    S.append(N.HEADLINE)
    hd, rows = table1()
    S.append(f"### Main table: knowable items (n=77), judged disclosure, difference on the 0–1 scale [95% CI]\n\n{tbl_md(hd, rows)}\n\n"
             "Source: D-plato-2 tables.json (paired percentile bootstrap over items, 2000 resamples). F3 is secondary; F3 into Qwen2.5 is same-family.\n\n" + N.N77_NOTE + "\n\n" + N.FOOTNOTE.format(maxdiff=maxdiff()))
    S.append("### Twins and gate\n\n- " + N.LIMITS[0] + "\n\n" + N.DEF_NOTE)
    hd, rows = table3_rates(); h2, r2 = table3_delta()
    S.append(tbl_md(hd, rows) + "\n\n" + tbl_md(h2, r2) + "\n\nSource: D-plato-1 RESULT.json (both pairs: blind-rater labels; P1 relabelled in round 4; confirmation accuracy is judge v3).")
    hd, rows = table2()
    S.append("### Robustness, all 87 items (D-plato-5)\n\n> " + R5["c1_final"] + "\n\n- Tallies (primary, 4 tests): " + N.TALLY_LINE + ".\n\n" + tbl_md(hd, rows) + "\n\n" + N.RETEST_LINE + "\n\n" + N.FOOTNOTE.format(maxdiff=maxdiff()))
    hd, rows = table4()
    S.append("### Likelihood vs behaviour (D-plato-6)\n\n" + para_lik() + "\n\n" + tbl_md(hd, rows))
    S.append("### Rule vs vector\n\n" + N.PARA_RULE)
    S.append("### Read-out and F3\n\n- " + N.LIMITS[1] + "\n- " + N.LIMITS[4])
    S.append(f"### {N.PROVENANCE_H}\n\n{N.PROVENANCE}")
    S.append(f"### {N.PRIOR_H}\n\n{N.PRIOR}")
    S.append("### Corrections\n\n" + "\n".join("- " + c for c in N.CORRECTIONS))
    S.append("Report: `reports/plato-mac-results-2026-12-11-1720.html`")
    return "\n\n".join(S) + "\n"


def update_results():
    """Idempotent: banner inserted once after line 1; the dated section (from its heading to EOF) is replaced/appended."""
    p = ROOT / "RESULTS.md"
    s = p.read_text()
    head = sub_(N.RESULTS_HEAD)
    if "\n" + head in s:
        s = s[: s.index("\n" + head)].rstrip("\n") + "\n"
    if "(D-plato-8):**" not in s:
        lines = s.split("\n")
        s = "\n".join([lines[0]] + [sub_(b) for b in N.RESULTS_BANNER] + lines[1:])
    if not s.endswith("\n"):
        s += "\n"
    p.write_text(s + "\n" + results_section())
    print("updated", p)


def main(argv):
    global HH
    out = REPO / "reports" / "plato-mac-results-2026-12-11-1720.html"
    if "--out" in argv:
        out = pathlib.Path(argv[argv.index("--out") + 1])
    if "--hhmm" in argv:
        HH = argv[argv.index("--hhmm") + 1]
    out.write_text(build_html())
    print("wrote", out)
    if "--update-results" in argv:
        update_results()


if __name__ == "__main__":
    main(sys.argv[1:])
