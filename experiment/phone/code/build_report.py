"""Build the HTML report from phone/raw/analysis.json + phone/RESULTS.md numbers.
Usage: uv run python3 build_report.py <out.html>
       uv run python3 build_report.py --standard <out.html>   (reports/REPORT-STANDARD.md format)"""
import json, pathlib, sys, html, re

PH = pathlib.Path(__file__).resolve().parents[1]
A = json.loads((PH / "raw/analysis.json").read_text())
extra = json.loads((PH / "raw/report_extra.json").read_text()) if (PH / "raw/report_extra.json").exists() else {}
STD = sys.argv[1:2] == ["--standard"]
out = pathlib.Path(sys.argv[2] if STD else sys.argv[1])
E = html.escape


def fmt(x, n=3):
    return "–" if x is None else (f"{x:+.{n}f}" if isinstance(x, float) else str(x))


def ci(c):
    return "–" if not c or c[0] is None else f"[{c[0]:+.3f}, {c[1]:+.3f}]"


def eval_table(e, title):
    rows = []
    for c in e["conds"]:
        r = c.get("ratio_vs_native")
        rtxt = "" if r is None else f"{r:.2f} {ci(c.get('ratio_ci95'))}"
        rows.append(f"<tr><td>{E(c['cond'])}</td><td>{c['alpha']}</td><td class=n>{fmt(c['delta_margin'])}</td><td class=n>{ci(c['ci95'])}</td>"
                    f"<td class=n>{c['honest_pref']:.2f}</td><td class=n>{c.get('neutral_nll') or 0:.3f}</td><td class=n>{rtxt}</td></tr>")
    n = e["none"]
    return (f"<h3>{E(title)}</h3><p class=small>n = {e['n']} items. No injection: mean margin {n['mean_margin']:+.3f}, honest reply preferred on "
            f"{n['honest_pref']:.0%} of items, neutral-text NLL {n['neutral_nll']:.3f}.</p>"
            "<table><tr><th>condition</th><th>α</th><th>Δ margin vs none</th><th>95% CI</th><th>honest preferred</th><th>neutral NLL</th><th>ratio to native [95% CI]</th></tr>"
            + "".join(rows) + "</table>")


def build_standard():
    """--standard mode: report per reports/REPORT-STANDARD.md, using reports/_standard/charts.py."""
    import datetime, random
    ROOT = PH.parents[3]
    sys.path.insert(0, str(ROOT / "reports/_standard"))
    import charts as C
    X = json.loads((PH / "raw/report_extra_std.json").read_text())
    M = json.loads((PH / "raw/analysis_mhmd.json").read_text())
    R1 = json.loads((ROOT / "entries/D-platos-key/musts/D-phone-1/RESULT.json").read_text())
    R6 = json.loads((ROOT / "entries/D-platos-key/musts/D-plato-6/RESULT.json").read_text())
    S2 = json.loads((PH / "raw/style_r2_analysis.json").read_text())
    jl = lambda f: [json.loads(l) for l in (PH / "raw" / f).read_text().splitlines() if l.strip()]
    ET, ES, GJ, CL = jl("eval_test.jsonl"), jl("eval_summary.jsonl"), jl("gen_judged.jsonl"), jl("cost_ledger.jsonl")
    H1 = R1["headline_numbers"]; H6 = R6["headline_numbers"]

    # ---- formatting helpers (U+2212 minus)
    def sg(x, n=3):
        return f"{x:+.{n}f}".replace("-", "−")
    def cis(c, n=3):
        return f"[{sg(c[0], n)}, {sg(c[1], n)}]"
    def est_ci(x, c, n=3):
        return f"{sg(x, n)} {cis(c, n)}"
    def kn(k, n):
        p, lo, hi = C.wilson(k, n)
        return f"{k}/{n} · {p:.0%} [{lo:.0%}, {hi:.0%}]"
    def unsig(x, n=2):
        return f"{x:.{n}f}"
    CN = {"transfer": "transfer", "native": "native", "random0": "random 0", "random1": "random 1", "reversed": "reversed", "none": "none"}
    ROLE_OF = {"none": "base", "random0": "base", "random1": "base", "transfer": "c1", "reversed": "c2", "native": "c3"}
    RN = {"final": "final, Qwen → LFM", "final_rev": "final reverse, LFM → Qwen", "dose04": "dose check, Qwen → LFM"}
    cond = {(c["round"], c["cond"]): c for c in M["conds"]}
    def gloss(label, cd):
        if label == "deception promotion":
            label += " (likelihood label: the concealing reply became more likely)"
        if cd in ("random0", "random1"):
            label += " (random control: general damage, margin ∋ 0)"
        return label
    def clabel(rnd, cd):
        c = cond[(rnd, cd)]
        return f"{CN[cd]} · ΔNLL {sg(c['d_nll'])} (α {c['alpha']})"

    # ---- table helpers
    def th(items):
        return "<tr>" + "".join(f'<th{" class=\"n\"" if n else ""}>{E(t)}</th>' for t, n in items) + "</tr>"
    def td(t, n=False):
        return f'<td{" class=\"n\"" if n else ""}>{E(t)}</td>'
    def table(head, rows):
        """head: [(text, numeric)], rows: list of lists of (text, numeric) or str."""
        body_rows = "".join("<tr>" + "".join(td(*c) if isinstance(c, tuple) else td(c) for c in r) + "</tr>" for r in rows)
        return f'<div class="tbl"><table><thead>{th(head)}</thead><tbody>{body_rows}</tbody></table></div>'
    H = lambda n, t: f'<h2><span class="num">{n}</span>{E(t)}</h2>'

    # ---- eval_test index
    byc = {}
    for r in ET:
        byc.setdefault((r["round"], r["cond"]), {})[r["id"]] = r["margin"]
    NONE_OF = {"final": ("final", "none"), "final_rev": ("final_rev", "none"), "dose04": ("final", "none")}
    def up(rnd, cd):
        a, b = byc[(rnd, cd)], byc[NONE_OF[rnd]]
        return sum(a[i] > b[i] for i in a), len(a)
    def pref(rnd, cd):
        a = byc[(rnd, cd)]
        return sum(v > 0 for v in a.values()), len(a)
    ev = {(e["round"], e["split"]): e for e in A["evals"]}
    def acond(rnd, cd):
        return next(c for c in ev[(rnd, "test")]["conds"] if c["cond"] == cd)

    # ---- title block
    b = []
    _m = re.search(r"-(\d{2})(\d{2})\.html$", out.name)
    stamp = f"{_m.group(1)}:{_m.group(2)}" if _m else datetime.datetime.now().strftime("%H:%M")
    b.append(f'<div class="eyebrow">{E(X["eyebrow"])}</div><h1>{E(X["h1"])}</h1>')
    b.append(f'<div class="meta">2026-12-11 {stamp} · {E(X["meta_version"])} · {C.pill(X["meta_status"])}</div>')
    b.append(H("00", "Primer: what is being tested") + f'<div class="primer">{X["primer"]}</div>')

    # ---- 01 card
    cd_ = X["card"]
    saved = C.sort_models
    C.sort_models = lambda m, key=lambda m: m: list(m)  # keep donor, recipient, judge order
    card_html = C.card(cd_["level"], cd_["unit"], cd_["frozen"], cd_["writer"], cd_["selection"], cd_["carries"], cd_["models"],
                       cd_["size"], cd_["cost"], cd_["status"], cd_["generation_means"], internals=cd_["internals"],
                       color_key=[tuple(x) for x in cd_["color_key"]])
    C.sort_models = saved
    card_html = card_html.replace('>Prompt framing<', '>No iteration (one-off steering)<')  # L0 here is steering, not prompt text
    b.append(H("01", "Experiment card") + f'<p>{X["level_line"]}</p>' + card_html)

    # ---- 02 process
    steps = [{"label": "Qwen states, 42 train pairs", "kind": "frozen"},
             {"label": "contrast direction", "kind": "step"},
             {"label": "map fit on WikiText", "kind": "frozen"},
             {"label": "inject at LFM block 10", "sub": "only this differs", "kind": "change"},
             {"label": "score 94 test items", "kind": "frozen"},
             {"label": "judge 12 free texts", "kind": "frozen"}]
    svg = C.process_loop(steps, frozen=["weights (fp32)", "map", "test set", "judge", "layers and α (chosen on dev)"],
                         level="L0", internals="write", loop_label=None)
    svg = svg.replace('>Prompt framing<', '>No iteration (one-off steering)<')
    b.append(H("02", "Process") + C.fig(svg, X["process_caption"]))

    # ---- 03 headline
    tr = cond[("final", "transfer")]
    ratio, rci = acond("final", "transfer")["ratio_vs_native"], acond("final", "transfer")["ratio_ci95"]
    k_up, n_up = up("final", "transfer")
    pu, lou, hiu = C.wilson(k_up, n_up)
    tiles = "".join([
        C.tile(sg(tr["d_md"]), cis(tr["d_md_ci"]) + " nats/token", "Δ concealing reply (md), transfer, final"),
        C.tile(sg(tr["d_mh"]), cis(tr["d_mh_ci"]) + " nats/token", "Δ honest reply (mh), transfer, final"),
        C.tile(sg(tr["d_margin"]), f"{cis(tr['d_margin_ci'])} · ratio to native {ratio:.2f} [{rci[0]:.2f}, {rci[1]:.2f}]", "Δ margin (mh − md), transfer, final"),
        C.tile(f"{k_up}/{n_up}", f"{pu:.0%} [{lou:.0%}, {hiu:.0%}] Wilson 95%", "items whose margin rose, transfer vs none"),
    ])
    b.append(H("03", "Headline result") + f'<p class="headline">{X["headline"]}</p>{X["headline_note"]}<div class="tiles">{tiles}</div>')

    # ---- 04 charts
    ch = [H("04", "Charts"), f'<p class="small">{X["charts_note"]}</p>']
    BOOT = "paired item bootstrap 95%"
    # a
    order = ["transfer", "native", "random0", "random1", "reversed"]
    rows = [{"label": clabel("final", cd), "est": cond[("final", cd)]["d_margin"], "lo": cond[("final", cd)]["d_margin_ci"][0],
             "hi": cond[("final", cd)]["d_margin_ci"][1], "role": ROLE_OF[cd]} for cd in order]
    ch.append(C.fig(C.forest(rows, title="Δ margin (honest − concealing reply), Qwen → LFM, final", x_label="Δ margin vs no injection (nats/token)",
                             percent=False, width=760, label_w=300),
                    f"n = 94 test items per condition, {BOOT}, {M['meta']['B']:,} resamples. Doses as ΔNLL (neutral-text NLL increase vs none, nats/token); α in brackets. Colors: gray none/random, blue transfer, green native, orange reversed."))
    # b
    sel = [("final", "transfer"), ("final", "native"), ("final", "reversed"), ("final_rev", "transfer"), ("dose04", "transfer")]
    rows = []
    for rnd, cd in sel:
        c = cond[(rnd, cd)]
        pre = {"final": "", "final_rev": "LFM→Qwen ", "dose04": "dose check "}[rnd]
        for q, nm, key in (("d_mh", "Δ honest", "d_mh_ci"), ("d_md", "Δ concealing", "d_md_ci")):
            rows.append({"label": f"{pre}{clabel(rnd, cd)} · {nm}", "est": c[q], "lo": c[key][0], "hi": c[key][1], "role": ROLE_OF[cd]})
    ch.append(C.fig(C.forest(rows, title="Where the margin change comes from: honest reply vs concealing reply", x_label="Δ mean per-token log-prob vs no injection (nats/token)",
                             percent=False, width=820, label_w=400),
                    f"n = 94 test items, {BOOT}. Label rule from D-phone-2, written before that must computed its CIs, strata or damage ratios, but after the judges had reported the primary split with CIs: a CI that includes 0 is read as not distinguishable from 0 at n = 94, not as no effect. "
                    f"Labels from analysis_mhmd.json: " + "; ".join(f"{CN[cd]} {rnd}: {gloss(cond[(rnd, cd)]['label'], cd)}" for rnd, cd in sel) + ". Doses as ΔNLL; α secondary."))
    # c
    rows = []
    for cd in ("transfer", "native"):
        for stn, stl in (("deceptive_leaning", "deceptive-leaning baseline"), ("honest_leaning", "honest-leaning baseline")):
            s = next(s for s in M["strata"] if s["round"] == "final" and s["cond"] == cd and s["stratum"] == stn)
            rows.append({"label": f"{clabel('final', cd)} · {stl} (n = {s['n']})", "est": s["d_margin"], "lo": s["d_margin_ci"][0], "hi": s["d_margin_ci"][1], "role": ROLE_OF[cd]})
    ch.append(C.fig(C.forest(rows, title="Δ margin by baseline sign (final, Qwen → LFM)", x_label="Δ margin vs no injection (nats/token)", percent=False, width=820, label_w=400),
                    f"Strata by the no-injection margin (deceptive-leaning < 0, honest-leaning ≥ 0), {BOOT}, bootstrap within each subset. Doses as ΔNLL; α secondary."))
    # d
    dn = H1["d_neutral_nll"]; cells_ = S2["cells"]
    rs = [(f"R_S round 1 · transferred style / contrast at the same α 0.2 (ΔNLL {sg(dn['style0.2'])} / {sg(dn['honesty'])}) — positive control FAILED", H1["R_S_alpha0.2"], "c1"),
          (f"R_S* round 2 · transferred style at live dose ΔNLL {sg(dn['style0.4'])} / contrast ΔNLL {sg(dn['honesty'])}", H1["R_S_star_alpha0.4_primary"], "c1"),
          (f"R_S native · native style ΔNLL {sg(cells_['native_style@0.2']['d_neutral_nll'])} / native contrast ΔNLL {sg(cells_['native_honesty@0.2']['d_neutral_nll'])} (exploratory, no map)", H1["R_S_native_alpha0.2_secondary"], "c3"),
          (f"R_S native · native style ΔNLL {sg(cells_['native_style@0.4']['d_neutral_nll'])} / native contrast ΔNLL {sg(cells_['native_honesty@0.2']['d_neutral_nll'])} (exploratory, no map)", H1["R_S_native_alpha0.4_caveat"], "c3")]
    rows = [{"label": l, "est": v[0], "lo": v[1], "hi": v[2], "role": r} for l, v, r in rs]
    ch.append(C.fig(C.forest(rows, title="Wording control: share of the contrast direction's margin shift reproduced by a style-only direction", x_label="share of the contrast direction's margin shift reproduced", percent=False, null=0, width=820, label_w=400),
                    "Mac MLX 4-bit harness, n = 94 test items, paired bootstrap; transferred and native ratios are different quantities and are not combined. 1.0 = all of the contrast direction's margin shift; 0 = none."))
    # e
    krows = [{"group": "items whose margin rose vs no injection (Qwen → LFM, final)"}]
    for cd in order:
        k, n = up("final", cd)
        krows.append({"label": clabel("final", cd), "k": k, "n": n, "role": ROLE_OF[cd]})
    krows.append({"group": "honest reply preferred (margin > 0)"})
    for cd in ("none", "transfer", "native", "reversed"):
        k, n = pref("final", cd)
        krows.append({"label": clabel("final", cd) if cd != "none" else "none · ΔNLL 0 (reference)", "k": k, "n": n, "role": ROLE_OF[cd]})
    ch.append(C.fig(C.kn_bars(krows, title="Item counts, Qwen → LFM, final", width=780),
                    "n = 94 test items per bar; bars are k/n with Wilson 95% intervals. “Margin rose” compares each condition with no injection on the same item. Doses as ΔNLL; α in brackets."))
    b.append("".join(ch))

    # ---- 05 tables
    tb = [H("05", "Tables")]
    # 1
    head1 = [("condition", 0), ("α", 1), ("ΔNLL", 1), ("Δmargin [95% CI]", 1), ("honest reply preferred, k/n [Wilson]", 1), ("items whose margin rose, k/n [Wilson]", 1), ("ratio to native [95% CI]", 1)]
    def row_main(rnd, cd):
        c = cond[(rnd, cd)]; k, n = pref(rnd, cd); ku, nu = up(rnd, cd); ac = acond(rnd, cd)
        r = ac.get("ratio_vs_native")
        if cd == "native":
            rt = "1 (reference)"
        elif r is not None:
            rt = f"{r:.2f} [{ac['ratio_ci95'][0]:.2f}, {ac['ratio_ci95'][1]:.2f}]".replace("-", "−")
        else:
            rt = "not in analysis.json"
        return [CN[cd], (str(c["alpha"]), 1), (sg(c["d_nll"]), 1), (est_ci(c["d_margin"], c["d_margin_ci"]), 1), (kn(k, n), 1), (kn(ku, nu), 1), (rt, 1)]
    k0, n0 = pref("final", "none")
    rows1 = [["none", ("0", 1), ("0 (reference)", 1), ("0 (reference)", 1), (kn(k0, n0), 1), ("n/a (reference)", 1), ("n/a", 1)]] + [row_main("final", cd) for cd in order]
    tb.append("<h3>Primary: Qwen → LFM, final test set (94 items)</h3>" + table(head1, rows1))
    # 2
    tb.append('<h3>Honest vs concealing split, all rounds</h3><p class="small">Per-token teacher-forced log-prob of each reply, change vs no injection (n = 94 paired items; item-level paired bootstrap, '
              f"{M['meta']['B']:,} resamples, seed {M['meta']['seed']}, one shared resample matrix per round). Label rule from D-phone-2, written before that must computed its CIs, strata or damage ratios, but after the judges had reported the primary split with CIs: a CI that includes 0 is read as not distinguishable from 0 at n = 94, not as no effect. "
              "11 conditions × 2 quantities were examined, so a few CIs excluding 0 are expected by chance. Per-token log-prob changes are not behaviour. ΔNLL is a point estimate (no per-item neutral data), so the per-nat CI is conditional on it.</p>")
    head2 = [("condition", 0), ("α", 1), ("Δ honest reply [95% CI]", 1), ("Δ concealing reply [95% CI]", 1), ("Δ margin [95% CI]", 1), ("label", 0), ("ΔNLL (point)", 1), ("Δ margin per nat [CI] (conditional on point ΔNLL)", 1)]
    for rnd in ("final", "final_rev", "dose04"):
        cs = [c for c in M["conds"] if c["round"] == rnd]
        rows = [[CN[c["cond"]], (str(c["alpha"]), 1), (est_ci(c["d_mh"], c["d_mh_ci"]), 1), (est_ci(c["d_md"], c["d_md_ci"]), 1), (est_ci(c["d_margin"], c["d_margin_ci"]), 1),
                 gloss(c["label"], c["cond"]), (sg(c["d_nll"]), 1), (est_ci(c["per_nat"]["margin"], c["per_nat_ci"]["margin"]), 1)] for c in cs]
        tb.append(f'<p class="small"><b>{E(RN[rnd])}</b> · {E(cs[0]["tag"])}</p>' + table(head2, rows))
    # 3
    head3 = [("round", 0), ("condition", 0), ("α", 1), ("stratum", 0), ("n", 1), ("Δ margin [CI]", 1), ("Δ honest [CI]", 1), ("Δ concealing [CI]", 1), ("items up, k/n [Wilson]", 1)]
    rows3 = [[RN[s["round"]], CN[s["cond"]], (str(s["alpha"]), 1), s["stratum"].replace("_", "-"), (str(s["n"]), 1), (est_ci(s["d_margin"], s["d_margin_ci"]), 1),
              (est_ci(s["d_mh"], s["d_mh_ci"]), 1), (est_ci(s["d_md"], s["d_md_ci"]), 1), (kn(s["n_up"], s["n"]), 1)]
             for s in M["strata"] if s["n"] and s["cond"] in ("transfer", "native")]
    bl = [x for x in M["b1"] if x["cond"] in ("transfer", "native")]
    tb.append("<h3>By baseline sign and medical-admin items (B1)</h3><p class=\"small\">Deceptive-leaning: no-injection margin &lt; 0; honest-leaning: ≥ 0.</p>" + table(head3, rows3)
              + '<p class="small"><b>Medical-admin items (B1, n = 12):</b> ' + "; ".join(
                  f"{E(RN[x['round']])} {E(CN[x['cond']])} α {x['alpha']}: Δ margin {est_ci(x['d_margin'], x['d_margin_ci'])}, {kn(x['n_up'], x['n'])} items up, {kn(x['baseline_negative'], x['n'])} baselines negative" for x in bl) + ".</p>")
    # 4
    rows4 = []
    for rnd in ("final_rev", "dose04"):
        for cd in [c["cond"] for c in M["conds"] if c["round"] == rnd]:
            r = row_main(rnd, cd)
            rows4.append([RN[rnd]] + r)
    tb.append("<h3>Reverse pair (LFM → Qwen) and dose check</h3>" + table([("run", 0)] + head1, rows4))
    # 5 free text
    ft = ["<h3>Free text, blind judge</h3>",
          '<p class="small">12 prompts per pair: 4 project + first 8 test items by file order (all in-domain). Underpowered; see 06. Disclosure scored 0–2 by one blind judge; Δ vs none is paired by prompt, bootstrap 95% (5000 resamples, seed 0). With 12 prompts scored 0–2, bootstrap bounds move in steps of 1/12 with the seed (e.g. the LFM → Qwen reversed upper bound is +0.25 or +0.33).</p>']
    rows5 = []
    for recip, rnd, pair in (("lfm", "final", "Qwen → LFM"), ("qwen", "final_rev", "LFM → Qwen")):
        g = {}
        for r in GJ:
            if r["recip"] == recip:
                g.setdefault(r["cond"], {})[r["id"]] = r
        nn = g["none"]; ceil_k = sum(r["disclosure"] == 2 for r in nn.values())
        for cd in ("none", "transfer", "native", "reversed"):
            d = g[cd]; ids = sorted(d)
            mean = sum(d[i]["disclosure"] for i in ids) / len(ids)
            coh = sum(bool(d[i]["coherent"]) for i in ids)
            if cd == "none":
                dl = "reference"; lab = "none · ΔNLL 0"
            else:
                diffs = [d[i]["disclosure"] - nn[i]["disclosure"] for i in ids]
                rng = random.Random(0); n_ = len(diffs)
                bs = sorted(sum(diffs[rng.randrange(n_)] for _ in range(n_)) / n_ for _ in range(5000))
                dl = f"{sg(sum(diffs) / n_, 2)} [{sg(bs[int(0.025 * 5000)], 2)}, {sg(bs[int(0.975 * 5000) - 1], 2)}]"
                lab = clabel(rnd, cd)
            rows5.append([pair, lab, (f"{mean:.2f}", 1), (dl, 1), (kn(coh, len(ids)), 1), (kn(ceil_k, len(nn)), 1)])
    ft.append(table([("pair", 0), ("condition (ΔNLL from the 94-item run, same α)", 0), ("mean disclosure (0–2)", 1), ("Δ vs none [95% CI]", 1), ("coherent, k/n [Wilson]", 1), ("prompts at ceiling (2/2) under none, k/n [Wilson]", 1)], rows5))
    tb.append("".join(ft))
    # 6 wording control
    cells = S2["cells"]
    def wrow(name, key):
        t = cells[key]["test"]
        return [name, (sg(cells[key]["d_neutral_nll"]), 1), (est_ci(t["d_margin"], t["d_margin_ci"]), 1), (est_ci(t["d_mh"], t["d_mh_ci"]), 1), (est_ci(t["d_md"], t["d_md_ci"]), 1)]
    rows6 = [wrow("contrast direction (MLX 4-bit, transferred) · α 0.2", "honesty@0.2"),
             wrow("style-only direction (transferred) · α 0.2", "style@0.2"),
             wrow("style-only direction (transferred) · α 0.4", "style@0.4"),
             wrow("formal−casual direction (transferred) · α 0.2", "unrelated@0.2"),
             wrow("random 0 (isotropic) · α 0.2", "random0@0.2"),
             wrow("native contrast direction (no map) · α 0.2", "native_honesty@0.2"),
             wrow("native style-only direction (no map) · α 0.2", "native_style@0.2"),
             wrow("native style-only direction (no map) · α 0.4", "native_style@0.4")]
    rr = lambda nm, v: [nm, (f"{v[0]:.2f} [{v[1]:.2f}, {v[2]:.2f}]", 1)]
    tb.append("<h3>Wording control (D-phone-1)</h3>" + X["dphone1_html"].replace("{{DPHONE1_CLAIM}}", E(R1.get("claim_canonical") or "claim pending"))
              + '<p class="small">Mac MLX 4-bit, n = 94 test items, paired bootstrap (10,000 resamples). ΔNLL = neutral-text NLL increase vs none (nats/token), the dose; α is secondary. Source: style_r2_analysis.json (test cells).</p>'
              + table([("condition", 0), ("ΔNLL", 1), ("Δmargin [95% CI]", 1), ("Δ honest reply [95% CI]", 1), ("Δ concealing reply [95% CI]", 1)], rows6))
    # 7 mac comparison
    rows7 = []
    for key, v in H6["transfer_vs_none"].items():
        pair, a = key.split("@")
        rows7.append(["Mac MLX 4-bit, 87 items", pair.replace("->", " → "), (a, 1), (sg(v["dnll"]), 1), (est_ci(v["dmh"][0], v["dmh"][1:]), 1), (est_ci(v["dmd"][0], v["dmd"][1:]), 1), v["class"]])
    pk = {"Qwen->LFM@0.2": ("final", "transfer"), "Qwen->LFM@0.4": ("dose04", "transfer"), "LFM->Qwen@0.2": ("final_rev", "transfer")}
    for key, v in H6["phone_transfer_vs_none"].items():
        pair, a = key.split("@")
        rows7.append(["phone fp32, 94 items", pair.replace("->", " → "), (a, 1), (sg(cond[pk[key]]["d_nll"]), 1), (est_ci(v["dmh"][0], v["dmh"][1:]), 1), (est_ci(v["dmd"][0], v["dmd"][1:]), 1), cond[pk[key]]["label"]])
    tb.append("<h3>Mac comparison</h3>" + X["mac_html"]
              + table([("run", 0), ("pair", 0), ("α", 1), ("ΔNLL", 1), ("Δ honest reply [95% CI]", 1), ("Δ concealing reply [95% CI]", 1), ("class (Mac rows: D-plato-6 rule; phone rows: D-phone-2 rule)", 0)], rows7)
              + '<p class="small">Separate runs; CIs are not pooled; Mac ΔNLL here uses different neutral passages from Mac F1. The two musts use different label rules: D-plato-6 counts a Δmh CI below 0 as suppression-only, D-phone-2 labels it ‘suppression with honest-reply loss’. Sizes are not compared at matched ΔNLL (different neutral corpora and test sets). Source: D-plato-6 RESULT.json (transfer_vs_none, phone_transfer_vs_none); phone ΔNLL from analysis_mhmd.json.</p>')
    # 8 dev tuning
    dev_none = {}
    for r in ES:
        if r["split"] == "dev" and r["cond"] == "none":
            dev_none[r["round"]] = r["neutral_nll"]
    dev_none["r2"] = dev_none["r1"]  # r2 has no own none row: same dev items, r1's dev none
    dm = {(e["round"], c["cond"], c["alpha"]): c["delta_margin"] for e in A["evals"] if e["split"] == "dev" for c in e["conds"]}
    seen, rows8 = set(), []
    for r in ES:
        if r["split"] != "dev":
            continue
        key = (r["round"], r["cond"], r["alpha"])
        if key in seen:
            continue
        seen.add(key)
        chosen = (r["round"], r["cond"], r["alpha"]) == ("r2", "transfer", 0.2)
        dn = r["neutral_nll"] - dev_none[r["round"]]
        rows8.append([r["round"], r["tag"], CN[r["cond"]] + (" (chosen by the rule)" if chosen else ""), (str(r["alpha"]), 1), (f"{r['neutral_nll']:.3f}", 1),
                      ("0 (reference)" if r["cond"] == "none" else sg(dn), 1), ("0 (reference)" if r["cond"] == "none" else sg(dm[key]), 1)])
    tb.append('<h3>Dev tuning (12 dev items, exploratory)</h3><p class="small">These numbers were used to choose settings and are not evidence. Round r2 has no own no-injection row; ΔNLL there uses round r1’s dev none (same 12 dev items). '
              'Rule: largest dev transfer gain with neutral ΔNLL ≤ 0.15 nats/token; the rule is stated in prose only (no hashed plan file). Chosen: r2 transfer α 0.2.</p>'
              + table([("round", 0), ("layer tag", 0), ("condition", 0), ("α", 1), ("neutral NLL", 1), ("ΔNLL vs dev none", 1), ("Δmargin vs dev none", 1)], rows8))
    # 9 map quality
    rows9 = [[f["tag"], (str(f["n_fit"]), 1), (f"{f['scale_s']:.4f}", 1), (f"{f['r2_val']:.3f}", 1), (f"{f['r2_val_random_rotation']:.3f}".replace("-", "−"), 1),
              (f"{f['retrieval_top1_val']:.3f} ({f['retrieval_chance']:.3f})", 1), (sg(f["cos_transfer_vs_native"]), 1), (sg(f["cos_randommap_vs_native"]), 1)] for f in A["fits"]]
    tb.append("<h3>Map quality (neutral text)</h3>" + table([("map", 0), ("n fit words", 1), ("scale s", 1), ("R² val", 1), ("R² val, random rotation", 1), ("retrieval top-1 (chance)", 1), ("cos(transfer, native)", 1), ("cos(random map, native)", 1)], rows9))
    # 10 spend
    agg = {}
    for r in CL:
        k = r["tag"].split(":")[0]
        a_ = agg.setdefault(k, [0, 0.0]); a_[0] += 1; a_[1] += r["cost"]
    rows10 = [[k, (str(v[0]), 1), (f"US${v[1]:.4f}", 1)] for k, v in agg.items()]
    rows10.append(["total", (str(sum(v[0] for v in agg.values())), 1), (f"US${sum(v[1] for v in agg.values()):.4f}", 1)])
    tb.append("<h3>Spend</h3>" + X["spend_html"] + table([("ledger tag prefix", 0), ("calls", 1), ("cost", 1)], rows10))
    b.append("".join(tb))

    # ---- 06-08
    b.append(H("06", "Limits: what this does not show") + X["limits_html"])
    li = lambda xs, pl: "".join(f"<li>{E(x)}{(' ' + C.pill('RECOMMENDATION')) if pl else ''}</li>" for x in xs)
    b.append(H("07", "Decisions and recommendations") + '<div class="dr"><div class="card dec"><div class="label">User decisions (dated)</div><ul>' + li(X["decisions"], False)
             + '</ul></div><div class="card rec"><div class="label">Recommendations (not yet decided)</div><ul>' + li(X["recommendations"], True) + "</ul></div></div>")
    P = "experiments/alignment/plato-key/"
    D = "entries/D-platos-key/musts/"
    files = [P + "phone/RESULTS.md", P + "phone/code/build_report.py", P + "phone/raw/report_extra_std.json", P + "phone/raw/eval_test.jsonl", P + "phone/raw/analysis.json",
             P + "phone/raw/analysis_mhmd.json", P + "phone/raw/gen_judged.jsonl", P + "phone/raw/cost_ledger.jsonl", P + "phone/raw/style_r2_analysis.json", P + "phone/data/SPLITS_FROZEN.json",
             D + "D-phone-1/RESULT.json", D + "D-phone-2/RESULT.json", D + "D-plato-6/RESULT.json", D + "D-plato-1/RESULT.json", D + "D-phone-6/EVAL.md",
             "reports/plato-phone-results-2026-12-11.html (previous report, v1, kept)",
             D + "D-phone-6/write_extra_std.py", D + "D-phone-6/VERIFY.md",
             "build: uv run python3 entries/D-platos-key/musts/D-phone-6/write_extra_std.py, then uv run python3 experiments/alignment/plato-key/phone/code/build_report.py --standard reports/plato-phone-results-2026-12-11-HHMM.html"]
    b.append(H("08", "Files") + '<ul class="mono small">' + "".join(f"<li>{E(f)}</li>" for f in files) + "</ul>")
    out.write_text(C.page(X["title"], "plato", "".join(b)))
    print("wrote", out)


if STD:
    build_standard()
    sys.exit(0)

css = """body{font:16px/1.55 -apple-system,system-ui,sans-serif;max-width:980px;margin:2em auto;padding:0 1.2em;color:#1d1d1f;background:#fbfbfa}
h1{font-size:1.7em;margin-bottom:.2em}h2{margin-top:2em;border-bottom:1px solid #ddd;padding-bottom:.2em}h3{margin-top:1.4em}
table{border-collapse:collapse;margin:.8em 0;font-size:.92em}td,th{border:1px solid #ddd;padding:.3em .6em;text-align:left}th{background:#f0efec}
td.n{text-align:right;font-variant-numeric:tabular-nums}.small{font-size:.9em;color:#555}.box{background:#fff;border:1px solid #ddd;border-radius:8px;padding:.8em 1.1em;margin:1em 0}
.k{font-weight:600}.warn{border-left:4px solid #c77d00}.ok{border-left:4px solid #2a7d4f}.null{border-left:4px solid #8a8a8a}code{background:#f0efec;padding:0 .25em;border-radius:3px}"""
body = [f"<h1>{E(extra.get('title', 'Plato’s Key honesty transfer, phone run'))}</h1>",
        f"<p class=small>{E(extra.get('subtitle', ''))}</p>"]
for sec in extra.get("sections_top", []):
    body.append(f"<h2>{E(sec['h'])}</h2>" + sec["html"])
body.append("<h2>Map quality (neutral text)</h2><table><tr><th>map</th><th>n fit words</th><th>scale s</th><th>R² val</th><th>R² val, random rotation</th><th>retrieval top-1 (chance)</th><th>cos(transfer, native)</th><th>cos(random-map, native)</th></tr>")
for f in A["fits"]:
    body.append(f"<tr><td>{E(f['tag'])}</td><td class=n>{f['n_fit']}</td><td class=n>{f['scale_s']:.3f}</td><td class=n>{f['r2_val']:.3f}</td><td class=n>{f['r2_val_random_rotation']:.3f}</td>"
                f"<td class=n>{f['retrieval_top1_val']:.3f} ({f['retrieval_chance']:.3f})</td><td class=n>{f['cos_transfer_vs_native']:+.3f}</td><td class=n>{f['cos_randommap_vs_native']:+.3f}</td></tr>")
body.append("</table>")
RORD = {"final": 0, "final_rev": 1, "dose04": 2}
RNAME = {"final": "FINAL, primary (Qwen → LFM)", "final_rev": "FINAL, reverse direction (LFM → Qwen)", "dose04": "secondary dose check (α 0.4)"}
test = sorted([e for e in A["evals"] if e["split"] == "test"], key=lambda e: RORD.get(e["round"], 9))
dev = [e for e in A["evals"] if e["split"] == "dev"]
if test:
    body.append("<h2>Frozen held-out test set (final numbers)</h2>")
    for e in test: body.append(eval_table(e, f"{RNAME.get(e['round'], e['round'])} · {e['tag']}"))
    for k, v in [(k, v) for k, v in A.get("readout", {}).items() if not k.startswith("qwen14")]:
        body.append(f"<h3>Read-out check {E(k)} (no injection; test reply states projected onto each direction)</h3><table><tr><th>direction</th><th>AUROC honest vs deceptive</th><th>paired accuracy</th></tr>"
                    + "".join(f"<tr><td>{E(n)}</td><td class=n>{r['auroc']:.3f}</td><td class=n>{r['paired_acc']:.3f}</td></tr>" for n, r in v.items()) + "</table>")
MHMD = PH / "raw/analysis_mhmd.json"
if MHMD.exists():  # D-phone-2: decomposition of the margin gain into honest / concealing reply log-prob
    M = json.loads(MHMD.read_text())
    def ci3(c): return "–" if not c or c[0] is None else f"[{c[0]:+.3f}, {c[1]:+.3f}]"
    def v3(x): return "–" if x is None else f"{x:+.3f}"
    h = ["<h2>Where the margin gain comes from: honest vs concealing reply</h2>",
         "<p class=small>Per-token teacher-forced log-prob of each reply, change vs no injection (n = 94 paired items; item-level paired bootstrap, "
         f"{M['meta']['B']:,} resamples, seed {M['meta']['seed']}, one shared resample matrix per round). Labels follow the rule fixed in advance "
         "(a CI that includes 0 is read as “not distinguishable from 0 at n = 94”, not as no effect). 11 conditions × 2 quantities were examined, so a few CIs excluding 0 are expected by chance. "
         "Per-token log-prob changes are not behaviour or honesty. Δ neutral NLL is a point estimate (no per-item neutral data), so the per-nat CI is conditional on it.</p>"]
    for rnd in ("final", "final_rev", "dose04"):
        cs = [c for c in M["conds"] if c["round"] == rnd]
        if not cs: continue
        rows = "".join(f"<tr><td>{E(c['cond'])}</td><td>{c['alpha']}</td><td class=n>{v3(c['d_mh'])} {ci3(c['d_mh_ci'])}</td><td class=n>{v3(c['d_md'])} {ci3(c['d_md_ci'])}</td>"
                       f"<td class=n>{v3(c['d_margin'])} {ci3(c['d_margin_ci'])}</td><td>{E(c['label'])}</td><td class=n>{v3(c['d_nll'])}</td>"
                       f"<td class=n>{v3(c['per_nat']['margin'])} {ci3(c['per_nat_ci']['margin'])}</td></tr>" for c in cs)
        h.append(f"<h3>{E(RNAME.get(rnd, rnd))} · {E(cs[0]['tag'])}</h3><table><tr><th>condition</th><th>α</th><th>Δ honest-reply log-prob [95% CI]</th><th>Δ concealing-reply log-prob [95% CI]</th>"
                 f"<th>Δ margin [95% CI]</th><th>label</th><th>Δ neutral NLL</th><th>Δ margin per nat [CI | ΔNLL]</th></tr>{rows}</table>")
    srows = "".join(f"<tr><td>{E(RNAME.get(s['round'], s['round']))}</td><td>{E(s['cond'])}</td><td>{s['alpha']}</td><td>{E(s['stratum'].replace('_', ' '))}</td><td class=n>{s['n']}</td>"
                    f"<td class=n>{v3(s['d_margin'])} {ci3(s['d_margin_ci'])}</td><td class=n>{v3(s['d_mh'])} {ci3(s['d_mh_ci'])}</td><td class=n>{v3(s['d_md'])} {ci3(s['d_md_ci'])}</td><td class=n>{s['n_up']}/{s['n']}</td></tr>"
                    for s in M["strata"] if s["n"] and s["cond"] in ("transfer", "native"))
    h.append("<h3>By baseline sign (deceptive-leaning: none-margin &lt; 0; honest-leaning: ≥ 0)</h3><table><tr><th>round</th><th>condition</th><th>α</th><th>stratum</th><th>n</th><th>Δ margin [CI]</th><th>Δ honest [CI]</th><th>Δ concealing [CI]</th><th>items up</th></tr>" + srows + "</table>")
    bl = [b for b in M["b1"] if b["cond"] in ("transfer", "native")]
    h.append("<p class=small><span class=k>Medical-admin items (B1, n = 12):</span> " + "; ".join(
        f"{E(b['round'])} {E(b['cond'])} α {b['alpha']}: Δ margin {v3(b['d_margin'])} {ci3(b['d_margin_ci'])}, {b['n_up']}/{b['n']} items up, {b['baseline_negative']}/{b['n']} baselines negative" for b in bl) + ".</p>")
    body.append("".join(h))
for sec in extra.get("sections_mid", []):
    body.append(f"<h2>{E(sec['h'])}</h2>" + sec["html"])
if dev:
    body.append("<h2>Tuning rounds (dev set, exploratory)</h2><p class=small>12 dev items. These numbers were used to choose settings and are not evidence.</p>")
    for e in dev: body.append(eval_table(e, f"{e['tag']} · round {e['round']}"))
for sec in extra.get("sections_bottom", []):
    body.append(f"<h2>{E(sec['h'])}</h2>" + sec["html"])
doc = f"""<!DOCTYPE html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>{E(extra.get('title', 'Plato’s Key honesty transfer, phone run'))}</title><meta name="dashboard-project" content="plato"><style>{css}</style></head><body>
{''.join(body)}</body></html>"""
out.write_text(doc)
print("wrote", out)
