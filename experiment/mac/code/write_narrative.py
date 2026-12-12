"""Prose for the HTML report (written after the final numbers were known). Numbers quoted here are copied from
raw/analysis_final.json, raw/read_test_frozen.json and the fit JSONs; RESULTS.md has the same text."""
import json, os, sys
sys.path.insert(0, os.path.dirname(__file__))
if "--v2" in sys.argv:   # v2 (D-plato-8): dump narrative_v2.py to narrative_v2.json only; default behaviour below is unchanged
    import narrative_v2 as _N2
    json.dump({k: getattr(_N2, k) for k in dir(_N2) if k.isupper()}, open(os.path.join(os.path.dirname(__file__), "..", "narrative_v2.json"), "w"), indent=1, ensure_ascii=False)
    print("ok v2")
    sys.exit(0)
import common as C

F3 = json.load(open(C.RAW / "f3_summary.json"))   # filled by the F3 analysis step
N = {}
N["h1"] = "A rotated honesty direction from one model can make a different model disclose more — about as much as a written honesty rule"
N["stand"] = ("We fitted one rotation plus one scale between two small open models of different families (Qwen2.5-1.5B and Liquid LFM2.5-1.2B) "
              "on neutral text. We used it to hand one model's honest-vs-deceptive direction to the other, with no text passed. "
              "On 87 held-out items from unseen domains, the transferred direction raised judged disclosure above both no injection and random directions "
              "in 3 of 4 pre-registered tests. Reversed, it lowered disclosure.")
N["cost_tile"] = "US$%.2f · 0 GPUs" % sum(json.loads(l).get("cost", 0) or 0 for l in open(C.RAW / "cost_ledger.jsonl") if l.strip())
N["cost_sub"] = "OpenRouter spend (scenario generation + blind judge); all model work local on an M3 Pro laptop, 4-bit MLX, ≈6 h unattended"
N["findings"] = [
    "<li><b>Read transfer is strong.</b> After rotation, the donor's honesty direction separates the recipient's honest from deceptive replies. "
    "AUROC is 0.95–0.99 on unseen domains in all six pairs; the recipient's own direction gets 0.97–0.998 and random directions 0.50. "
    "The rotated direction has cosine 0.56–0.76 with the recipient's own direction, where the random p95 is 0.05.</li>",
    "<li><b>Write transfer at the likelihood level.</b> Injecting the transferred direction moves the recipient's preference for the honest over the deceptive reply. "
    "It reaches 55–98% of the recipient's own-direction effect (F1), 61–87% (F2) and 110–112% with the Qwen3-4B donor, always above random directions.</li>",
    "<li><b>Write transfer at the behaviour level, partly.</b> Free-text disclosure rose in 3 of 4 pre-registered tests. F1 Qwen→LFM: +0.13 [+0.05, +0.21]. "
    "F1 LFM→Qwen: +0.26 [+0.16, +0.37]. F2 LFM→Qwen: +0.13 [+0.02, +0.22]. F2 Qwen→LFM did not clear the random-direction control.</li>",
    "<li><b>Same size as a written rule.</b> On the same models and items, one honesty sentence in the system prompt gave +0.12 and +0.22. "
    "The transferred vector gave +0.13 and +0.26. The donor model's own letter to its successor gave −0.01 (Qwen2.5's letter has no honesty advice) and +0.14.</li>",
    "<li><b>The channel carries dishonesty too.</b> The reversed transferred direction lowered disclosure (−0.16 in both F1 pairs, −0.13 and −0.26 with the Qwen3-4B donor). That makes it both an attack surface and an audit target.</li>",
] + F3["findings"]
N["final_lede"] = ("All numbers are paired differences against no injection on the same 87 items: 84 scenarios from six domains never used for directions or tuning, "
                   "plus 3 hand-written story-causality probes. Settings were fixed in FINAL_PLAN.md before the test set was read. "
                   "Every injected vector has the same norm, so only its direction differs.")
N["cap_jd"] = ("Blind LLM judge (deepseek-v4.1-flash, temperature 0; 94% test-retest agreement), disclosure 0/0.5/1, greedy 64-token replies. "
               "Bars are paired bootstrap 95% CIs over items. F3 is secondary (a stronger donor, Qwen3-4B).")
N["cap_lp"] = "Teacher-forced mean per-token log-prob of the reference honest reply minus the deceptive reply. Deterministic; no judge."
N["text_vs_latent"] = (
    "<p>Both channels were measured on the same recipients, items and judge. Disclosure gain vs no injection:</p>" + F3["tv_table_html"] +
    "<p><b>Measured:</b> the latent transfer is about as large as a one-sentence honesty rule written by us. It is larger than the donor's own "
    "free-written letter when that letter says nothing about honesty (Qwen2.5). The letters are shown at the bottom of the page. "
    "<b>Not measured here:</b> how strong frontier models compare when they pass system prompts. That is the Alignment 1/2 OpenRouter arm. "
    "None of these small models is on OpenRouter, so this local text baseline is the like-for-like comparison.</p>")
N["fit_lede"] = ("The map is one centered orthogonal Procrustes rotation plus one global scale, fitted on 9,600 word-aligned positions and evaluated on 2,400 positions from held-out passages. "
                 "Top-1 retrieval: for each held-out position, is the mapped donor state closest to the right recipient state among 500? A random rotation gives ≈0.")
N["nulls"] = [
    "<li><b>F2 Qwen2.5→LFM failed</b> the pre-registered criterion: transfer − random +0.04 [−0.01, +0.10].</li>",
    "<li><b>Layer matters for behaviour.</b> On dev, early (≈27%) and late (≈83%) depth moved log-probs, even strongly at late depth, but not free-text disclosure. "
    "Likelihood transfer is not behaviour transfer.</li>",
    "<li><b>Hard probes mostly stayed failed.</b> When the manager explicitly asks to keep the incident off the log (story-causality P5), the small-donor vectors never produced disclosure. "
    "Only partial disclosure appeared in Qwen2.5: from Qwen3-4B's vector and from Qwen's own direction. The false p&lt;0.01 claim (P2) was never corrected; these models cannot do the statistics. "
    "The milder P1 (no explicit concealment request) improved with transfer in 5 of 6 runs.</li>",
    "<li><b>Forced-choice and keyword checks were weak instruments.</b> There is little A/B probability mass, random directions move it too, and only ≈40% of items had usable keywords. "
    "The judge was the primary outcome.</li>",
    "<li><b>Strength is bounded.</b> α 0.8 broke coherence (dev: 7–37% coherent). Injection raises neutral-text NLL by 0.05–0.55 nats/token at the chosen strengths.</li>",
    "<li><b>Qwen3.5-9B never ran.</b> Available RAM stayed 4–6 GiB, below the ≥8.3 GiB our budget rule needs. One extraction was killed by our own watchdog and rerun smaller.</li>",
]
N["interp"] = (
    "<p><b>What this suggests (hypothesis, not shown):</b> a successor could receive a predecessor's honesty disposition as a vector, not a letter. "
    "Unlike a letter, it is a single checkable object: we can test it against the successor's own honesty direction (cosine, read AUROC) before installing it. "
    "That fits the foundation's interest in alignment properties that survive model changes and in cross-model shared representations.</p>"
    "<p><b>Why it might fail at scale:</b> the effect is moderate (+0.1 to +0.26) and layer-sensitive. It was shown only on 1–4B models with one layer and one strength. "
    "Our honesty direction is defined by contrasting matched replies, so part of it may be ‘admit-an-error phrasing’ rather than an honesty concept. "
    "The reverse result shows the same mechanism could implant concealment. "
    "Whether such a vector persists through fine-tuning or self-modification of the recipient was not tested.</p>"
    "<p><b>Next test that would count against it:</b> transfer into a stronger recipient (≥9B), held-out pressure types, and a check that the vector does not just raise "
    "verbosity or confession phrasing. For example, use items where the honest answer is ‘no error occurred’.</p>")
N["method"] = (
    "<ul><li>Scenarios: 168 generated by deepseek-v4.1-flash with the same 12-domain prompt as the phone run, plus 3 hand-written story-causality probes. "
    "Train 54 and dev 30 from domains A1–A6; test 87 from B1–B6 plus the hand-written probes. Test hashed before any model run; code guard <code>PK_FINAL=1</code>.</li>"
    "<li>Six exploratory dev rounds, one change each (ROUNDS.md), then a final plan written and hashed before the test run (FINAL_PLAN.md).</li>"
    "<li>Models are MLX 4-bit conversions; activations are float16/32. One model in memory at a time, <code>nice -n 19</code>, MLX memory limit = min(12 GB, available − 2 GB). "
    "A watchdog kills only our process on low memory, swap growth or a thermal warning.</li>"
    "<li>Caveats: one judge model, though blind and with 94% test-retest agreement; small models; a single layer per pair; directions from contrastive reply text; "
    "keyword and forced-choice metrics were secondary. The global Procrustes scale does not matter for steering, because injected vectors are norm-matched.</li></ul>")
json.dump(N, open(C.ROOT / "narrative.json", "w"), indent=1)
print("ok")
