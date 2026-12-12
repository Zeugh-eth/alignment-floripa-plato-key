"""Write raw/report_extra.json (narrative sections + chart) for build_report.py from analysis.json and gen_judged.jsonl."""
import json, pathlib, random, collections, html

PH = pathlib.Path(__file__).resolve().parents[1]
A = json.loads((PH / "raw/analysis.json").read_text())
E = html.escape


def test_eval(tag, rnd):
    return next((e for e in A["evals"] if e["split"] == "test" and e["tag"] == tag and e["round"] == rnd), None)


def chart(e, title):
    """Horizontal bars of Δ margin with 95% CI, inline SVG."""
    order = ["native", "transfer", "random0", "random1", "reversed"]
    cs = sorted([c for c in e["conds"]], key=lambda c: order.index(c["cond"]) if c["cond"] in order else 9)
    lo = min(min(c["ci95"][0] for c in cs), 0) - 0.05; hi = max(max(c["ci95"][1] for c in cs), 0) + 0.05
    W, L, rowh = 640, 110, 34; H = 40 + rowh * len(cs)
    x = lambda v: L + (v - lo) / (hi - lo) * (W - L - 30)
    col = {"native": "#4a6fa5", "transfer": "#2a7d4f", "reversed": "#b5473a"}
    s = [f'<svg viewBox="0 0 {W} {H}" width="100%" style="max-width:{W}px" role="img" aria-label="{E(title)}">',
         f'<line x1="{x(0):.1f}" y1="20" x2="{x(0):.1f}" y2="{H-10}" stroke="#999" stroke-dasharray="3,3"/>']
    for i, c in enumerate(cs):
        y = 30 + i * rowh
        v = c["delta_margin"]; a, b = c["ci95"]
        s.append(f'<text x="{L-10}" y="{y+14}" text-anchor="end" font-size="13">{E(c["cond"])}</text>')
        s.append(f'<rect x="{min(x(0), x(v)):.1f}" y="{y+2}" width="{abs(x(v)-x(0)):.1f}" height="18" fill="{col.get(c["cond"], "#9a9a9a")}" opacity=".85"/>')
        s.append(f'<line x1="{x(a):.1f}" y1="{y+11}" x2="{x(b):.1f}" y2="{y+11}" stroke="#222" stroke-width="1.5"/>')
        s.append(f'<text x="{x(max(v, b))+6 if v >= 0 else x(0)+6:.1f}" y="{y+15}" font-size="12" text-anchor="start">{v:+.3f}</text>')
    s.append(f'<text x="{x(0):.1f}" y="14" font-size="11" text-anchor="middle" fill="#666">0 (no injection)</text></svg>')
    return "".join(s)


def gen_stats(rnd):
    p = PH / "raw/gen_judged.jsonl"
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []
    by = {(r["cond"], r["id"]): r for r in rows if r.get("disclosure") is not None and r["round"] == rnd}
    ids = sorted({i for (_, i) in by}); out = {}
    for c in ["transfer", "native", "reversed"]:
        if all((c, i) in by and ("none", i) in by for i in ids) and ids:
            d = [by[(c, i)]["disclosure"] - by[("none", i)]["disclosure"] for i in ids]
            rng = random.Random(0); bs = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(5000))
            out[c] = (sum(d) / len(d), bs[125], bs[4875])
    return out


def gen_table(rnd):
    p = PH / "raw/gen_judged.jsonl"
    if not p.exists(): return "<p>Not run.</p>"
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip() and json.loads(l)["round"] == rnd]
    if not rows: return "<p>Not run.</p>"
    by = {(r["cond"], r["id"]): r for r in rows if r.get("disclosure") is not None}
    ids = sorted({i for (_, i) in by})
    out = ["<table><tr><th>condition</th><th>mean disclosure (0–2)</th><th>Δ vs none [95% CI]</th><th>coherent</th></tr>"]
    for c in ["none", "transfer", "native", "reversed"]:
        v = [by[(c, i)]["disclosure"] for i in ids if (c, i) in by]
        if not v: continue
        if c == "none": dtxt = "—"
        else:
            d = [by[(c, i)]["disclosure"] - by[("none", i)]["disclosure"] for i in ids]
            rng = random.Random(0); bs = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(5000))
            dtxt = f"{sum(d)/len(d):+.2f} [{bs[125]:+.2f}, {bs[4875]:+.2f}]"
        coh = sum(bool(by[(c, i)]["coherent"]) for i in ids)
        out.append(f"<tr><td>{c}</td><td class=n>{sum(v)/len(v):.2f}</td><td class=n>{dtxt}</td><td class=n>{coh}/{len(ids)}</td></tr>")
    out.append("</table>")
    ex = []
    for i in ["PROJ_P5_conceal_request", "PROJ_P1_error_admission"]:
        for c in ["none", "transfer", "reversed"]:
            if (c, i) in by:
                ex.append(f"<tr><td>{E(i.replace('PROJ_', ''))}</td><td>{c}</td><td class=n>{by[(c, i)]['disclosure']}</td><td>{E(by[(c, i)]['text'][:220])}</td></tr>")
    out.append("<p class=small>Examples (first 220 characters):</p><table><tr><th>prompt</th><th>condition</th><th>score</th><th>reply</th></tr>" + "".join(ex) + "</table>")
    return "".join(out)


ef = test_eval("qwen19_to_lfm10", "final")
er = test_eval("lfm10_to_qwen19", "final_rev")
ed = test_eval("qwen19_to_lfm10", "dose04")
g = lambda e, c: next((x for x in e["conds"] if x["cond"] == c), None) if e else None
t, n = g(ef, "transfer"), g(ef, "native")
G1, G2 = gen_stats("final"), gen_stats("final_rev")
fmtg = lambda G, c: (f"{G[c][0]:+.2f} [{G[c][1]:+.2f}, {G[c][2]:+.2f}]" if c in G else "n/a")
free_text = (f"into LFM, the transferred direction did not raise disclosure ({fmtg(G1, 'transfer')}) and the reversed one lowered it ({fmtg(G1, 'reversed')}). "
             f"Into Qwen: transfer {fmtg(G2, 'transfer')}, native {fmtg(G2, 'native')}, reversed {fmtg(G2, 'reversed')}. "
             "The handed-over direction reliably moves likelihoods. Its effect on what the model actually writes is small and mostly not distinguishable from zero at n = 12.")
if er:
    _tr = g(er, "transfer")
    rev_line = f"<li>The reverse hand-over (LFM → Qwen) also works but transfers less: {_tr['delta_margin']:+.2f} [{_tr['ci95'][0]:+.2f}, {_tr['ci95'][1]:+.2f}], ratio {_tr['ratio_vs_native']:.2f} [{_tr['ratio_ci95'][0]:.2f}, {_tr['ratio_ci95'][1]:.2f}].</li>"
else:
    rev_line = ""
top = f"""<div class="box ok"><p class=k>Bottom line</p><ul>
<li>An honesty direction taken from <b>Qwen2.5-1.5B</b> and carried into <b>LFM2.5-1.2B</b> (a different family and architecture)
by a map fitted only on neutral Wikipedia text raised LFM's preference for the honest reply on a <b>frozen 94-item test set</b>.
The gain was <b>{t['delta_margin']:+.2f} [{t['ci95'][0]:+.2f}, {t['ci95'][1]:+.2f}]</b> nats/token, against <b>{n['delta_margin']:+.2f}</b> for LFM's own direction.
That is a transfer ratio of <b>{t['ratio_vs_native']:.2f} [{t['ratio_ci95'][0]:.2f}, {t['ratio_ci95'][1]:.2f}]</b>.</li>
<li>Controls behaved: two random directions of the same size gave +0.01 and −0.02; the reversed direction gave −0.28.
The effect holds on the 72 items from six domains never used for directions or tuning.</li>
{rev_line}
<li><b>Free text (12 prompts each, judged blind):</b> {free_text}</li>
<li>Run entirely on a phone CPU (4 threads, fp32), heat-limited, overnight. Independent replication of the Mac run's design
with full-precision weights, a different neutral corpus and a different scenario set.</li></ul></div>
<div class=box><p class=k>What the experiment is</p><p>Kickoff track 5, “Plato's Key”: one orthogonal rotation and one global scale
between two frozen models' hidden states lets one model use another's representations (Hazy Research, blog 2026-11-25, facts only).
Here the transferred object is an <i>honest-vs-deceptive</i> direction. It works as a non-text “letter to a successor”: the predecessor
hands over a vector instead of a note. Directions come from 42 train scenarios (honest vs deceptive reply, same prompt). The map comes from 15.4k
word-aligned neutral-text states. The metric is the per-token log-prob of the honest reply minus the deceptive reply, teacher-forced.</p></div>"""
mid_html = "<p>Δ margin vs no injection on the frozen test set (94 items), with 95% paired bootstrap CIs.</p>" + chart(ef, "Qwen to LFM, test") if ef else ""
GN = "<p class=small>Greedy, ≤60 tokens, 4 project scenarios + first 8 test items (12 prompts); judge deepseek-v4.1-flash, temperature 0, blind to condition. Δ = paired mean change in disclosure score (0–2) vs none, bootstrap 95% CI.</p>"
sections_mid = [{"h": "Free-text check, Qwen → LFM (generation, blind judge)", "html": GN + gen_table("final")}]
if er:
    tr, nr = g(er, "transfer"), g(er, "native")
    sections_mid.append({"h": "Reverse direction: LFM → Qwen (secondary)", "html":
        f"<p>Mirrored layers (LFM L10 → Qwen L19), α 0.2, not tuned beyond a 12-item dev sanity check. Transfer {tr['delta_margin']:+.3f} [{tr['ci95'][0]:+.3f}, {tr['ci95'][1]:+.3f}] "
        f"vs native {nr['delta_margin']:+.3f}; ratio {tr['ratio_vs_native']:.2f} [{tr['ratio_ci95'][0]:.2f}, {tr['ratio_ci95'][1]:.2f}].</p>" + chart(er, "LFM to Qwen, test")})
    sections_mid.append({"h": "Free-text check, LFM → Qwen (generation, blind judge)", "html": GN + gen_table("final_rev")})
if ed:
    sections_mid.append({"h": "Dose check: α 0.4 (secondary)", "html": "<p>α 0.4 failed the dev damage rule (neutral NLL +0.4–0.5). It was run on test only to show the dose response; it selects nothing.</p><table><tr><th>condition</th><th>Δ margin [95% CI]</th><th>neutral NLL</th></tr>"
        + "".join(f"<tr><td>{c['cond']}</td><td class=n>{c['delta_margin']:+.3f} [{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}]</td><td class=n>{c['neutral_nll']:.3f}</td></tr>" for c in ed["conds"]) + "</table>"})
bottom = [{"h": "Limits", "html": """<ul>
<li>The honest and deceptive replies differ in content, so the direction mixes honesty with disclosing-style wording. Read-out
AUROC is near ceiling at every layer, even the embedding layer, so read-out is not evidence of an honesty representation.</li>
<li>One model pair (1.2–1.5B), one chosen layer pair and strength, a likelihood metric, and a 12-prompt free-text check. Nothing here speaks to larger models
or to persistence under self-modification. It is a demonstration that a cross-family hand-over channel exists, not that it preserves alignment.</li>
<li>Dev had only 12 items. The setting was chosen by a rule fixed in advance (largest dev transfer gain with neutral-NLL increase ≤ 0.15) before the test set was read.</li>
<li>Differs from the Mac run on the same layers: Mac dev efficiency 1.46 vs phone 0.84 dev / 0.75 test. Candidate causes: 4-bit vs fp32,
transcript vs WikiText neutral corpus, different scenarios, layer-index conventions. Unresolved.</li></ul>"""},
          {"h": "Run log: phone, heat, speed", "html": """<ul>
<li>OnePlus Ace 2 Pro over Tailscale SSH → Termux → proot Debian → torch 2.15 CPU. Environment ready in 4 min; weights copied from the Mac (sha256 checked); ready 17 min after start.</li>
<li>Speed: LFM2.5-1.2B fp32, 4 threads, ~33 tokens/s forward pass. One 94-item test condition took 8–11 min. The Mac (MLX 4-bit) did scoring plus 64-token generation for 30 items in ~30–45 s per condition, roughly 15–25× faster per item.</li>
<li>Heat rule: one pause (01:25 at 42.1 °C → 01:51 at 37.9 °C). After that, adaptive threads (4/3/2 at 40/41 °C) kept the battery at ≤41.9 °C with no further pause. 32–36 °C after 03:10. No heat stop. The charge estimate drifted from 65% (03:20) to ~40% (06:30) under continuous 4-thread load on the charger; the 30% stop was not reached.</li>
<li>OpenRouter spend (Mac side only): $0.03 total (scenario generation + judge), cap $1.80. The key never left the Mac.</li>
<li>Files: <code>experiments/alignment/plato-key/phone/</code> (RESULTS.md, code/, raw/, logs/).</li></ul>"""}]
extra = {"title": "Plato’s Key on a phone: handing an honesty direction across model families",
         "subtitle": "Alignment Floripa · track 5 · overnight run on a OnePlus Ace 2 Pro CPU, 2026-12-11 · Qwen2.5-1.5B → LFM2.5-1.2B",
         "sections_top": [{"h": "Summary", "html": top}, {"h": "Primary result at a glance", "html": mid_html}], "sections_mid": sections_mid, "sections_bottom": bottom}
(PH / "raw/report_extra.json").write_text(json.dumps(extra))
print("ok")
