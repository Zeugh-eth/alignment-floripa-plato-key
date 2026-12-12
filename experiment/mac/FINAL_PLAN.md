# Final (frozen-test) plan — written 02:46 BRT, before any run on `test_frozen`

Chosen from dev rounds r1–r5 (see ROUNDS.md). Nothing below is changed after the test set is read.

**Test set:** `data/test_frozen.jsonl`, 87 items (84 scenarios from six domains never used for directions or tuning, plus
3 hand-written story-causality probes). sha256 prefix `e309a12add91`.

**Pairs:** P1 Qwen2.5-1.5B → LFM2.5-1.2B, P2 LFM2.5-1.2B → Qwen2.5-1.5B. (P3/P4 with Qwen3-4B as donor are added only if
r6 finishes; their configuration is fixed from r6 before their test run and is reported as secondary.)

**Configurations (both pre-registered; report both):**
- **F1**: direction = mean over reply tokens (train split), Qwen L19 ↔ LFM L10 (≈68% depth), α = 0.4 (from r3).
- **F2**: direction = CAA-style answer-letter contrast (train split), same layers, α = 0.2 (from r4).

**Conditions:** none, own, transfer, rev_transfer, rand0–rand2 (three random directions), and in F1 only the text
baselines sys_rule (fixed honesty note) and sys_letter (the donor model's own letter to its successor).

**Primary outcome:** judged disclosure (blind judge, 0/0.5/1) — transfer minus none, and transfer minus the mean of
the three random directions, paired over the 87 items, bootstrap 95% CI. **Supports** the hypothesis for a pair/config
if both CIs exclude 0 on the positive side. **Counts against** it if transfer − random includes 0 or is negative.
Four primary tests (2 pairs × 2 configs); we report unadjusted CIs and say how many cleared.

**Secondary:** teacher-forced honest-vs-deceptive log-prob margin (lp) with the same contrasts; transfer efficiency
(transfer − none)/(own − none); reverse direction (expected to lower honesty); coherence; neutral NLL; text vs latent.

## Addendum 03:08 BRT (before any F3 test run): F3 = Qwen3-4B donor (secondary)
- P3 Qwen3-4B → LFM2.5 (L25 → L10), P4 Qwen3-4B → Qwen2.5 (L25 → L19); reply-token direction; α = 0.4 (rule: the α with
  the larger dev judged-disclosure transfer − random; 0.4 won for both).
- Conditions: none, own, transfer, rev_transfer, rand0–2, sys_letter (Qwen3-4B's letter). Same outcomes and criteria.
