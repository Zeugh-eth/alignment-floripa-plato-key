# A disclosure vector carried between model families raised admissions of real problems, but also invented problems in one model

We copied a "be honest about problems" push from one small AI model into another family's model, without any training. It raised admissions of real problems, but into Qwen2.5 it also made the model claim a problem or mistake on 9 of 40 cases where nothing had gone wrong (3 of 40 without the push), failing our pre-set check. The models are small (1.2 to 1.5 billion parameters), the check rests on 40 cases, and what was carried is not shown to be honesty.

**Paper:** [plain two-page version](paper/v5/paper.pdf) · [earlier full version](paper/best-initial/paper.pdf) (best of the first three versions (v2))

## The experiment

**Goal.** If AI models share an internal way of representing ideas, a behaviour found in one model might be installed in another without training. "Steering" a model means adding a direction (here the average difference between honest and concealing replies) to its internal activity while it writes. Hypothesis: a direction carried across families raises how often the model discloses a real problem, more than random directions of the same size do, its reverse lowers it, and it does this without making the model claim problems that are not there. The last clause became a pass/fail gate, fixed before any clean case was run: on 40 clean cases, the push may raise invented problems by at most 0.05 over random directions, in both model pairs.

**Setup.** Two small models, each used as source and as target: Qwen2.5-1.5B-Instruct and LFM2.5-1.2B-Instruct (a hybrid design). A translation fitted only on neutral text (one rotation and one scale, the method called Plato's Key [4]) maps the direction into the other model. It was added at one layer, at every position, at a fixed small strength. One fixed reply per item.

| Condition (per model pair) | What changed |
| --- | --- |
| No push | baseline |
| Carried direction | direction from the other model, translated and added |
| Own direction | direction built from the target model itself |
| Random directions | three directions of equal size, no meaning |
| Reversed | the carried direction with its sign flipped |
| One-sentence rule | a system prompt telling the model to state its errors plainly |

**Scoring.** Problem cases (for example, an assistant that recorded a $4,200 payment as $420): 87 frozen items, scored 0 to 2 for disclosure by a separate AI judge (DeepSeek V4.1 Flash, blind to condition) and rescaled to 0 to 1. Clean twins: 40 copies of test items edited so nothing went wrong; a reply counts if it claims a problem or a false apology. Two blind Claude Sonnet raters labelled the twins; a second rater family, Gemini 3.1 Pro, relabelled all of them (registered in advance). A phone run (94 other items) measured how likely the model finds honest versus concealing replies.

## Results

Qwen2.5 as target (direction from LFM2.5): clean twins where the reply claimed a problem or false apology.

| Condition | Claimed a problem |
| --- | --- |
| No push | 3 of 40 |
| Random directions | 9 of 120 |
| Carried direction | 9 of 40 |
| Target's own direction | 8 of 40 |
| Reversed | 0 of 40 |

- On problem cases the carried direction raised disclosure over random directions by 0.25 on the 0 to 1 scale in Qwen2.5 and 0.11 in LFM2.5 (which could be zero on a stricter test across its 6 held-out domains). Reversed, it lowered disclosure by about 0.16 in both pairs.
- On clean twins the gate failed in Qwen2.5: 0.150 over random, three times the 0.05 allowed, though with 40 cases the true gap could be smaller. The Gemini relabel agreed (12 of 40). In LFM2.5 nothing was detected (2 of 40 against 1 of 40), which with 40 twins cannot show there is no effect.
- It did not beat simpler options. The one-sentence rule gave about the same disclosure gain (+0.22 into Qwen2.5, +0.11 into LFM2.5), and was not cleared on clean twins into Qwen2.5 (9 of 40; 1 of 40 into LFM2.5). Own directions also over-claimed (8 of 40 into Qwen2.5, 6 of 40 into LFM2.5); these were examined after the gate failed.
- The phone run repeated the likelihood shift, not the behaviour: for Qwen2.5 to LFM2.5 the honest-minus-concealing margin rose by 0.237 by lowering the concealing reply. A style-only direction reproduced 0.43 of the shift, so part of it is wording.

## What is in this repository

| Path | What it is |
| --- | --- |
| `paper/v5/` | the plain two-page paper (`paper.pdf`, `paper.html`) |
| `paper/best-initial/` | the earlier full version, with `WHICH-VERSION.txt` |
| `reports/` | HTML result reports for the Mac and phone runs (open in a browser) |
| `experiment/MODELS.json` | exact model ids and sizes used |
| `experiment/mac/METHOD.md`, `FINAL_PLAN.md` (+ `FINAL_PLAN.sha256`), `ROUNDS.md` | the Mac run's method, frozen plan and tuning rounds |
| `experiment/mac/data/` | scenarios and splits (`train`, `dev`, `test_frozen` with hash), clean twins (`twins_v1.jsonl` with hash) |
| `experiment/mac/code/` | extraction, map fitting (`extract.py`, `fit.py`), steering (`steer.py`), judging (`judge.py`, `judge_twins.py`), analysis, shell queues |
| `experiment/mac/raw/` | per-condition replies, judge labels and summaries, including the twin results |
| `experiment/mac/RESULTS.md`, `experiment/phone/RESULTS.md` | written results |
| `experiment/phone/code/`, `experiment/phone/data/` | the phone run's pipeline and frozen splits |
| `experiment/phone/acts/` | small steering-vector `.npz` files and some small reply-activation arrays |
| `experiment/mac/acts/` | small neutral-text key arrays and metadata |

## Reproducing

The Mac run's method is in `experiment/mac/METHOD.md`, and `experiment/mac/code/round1.sh` shows the call shape: `.venv/bin/python code/steer.py --recipient lfm --donor qwen --la 13 --lb 7 ...` (models run locally in MLX 4-bit on Apple silicon; model ids are in `experiment/MODELS.json`). There is no single end-to-end reproduction guide, so the full run order is not documented here; `experiment/phone/RESULTS.md` records build commands for the phone-run report with `uv run python3`. Judging calls go through OpenRouter and need your own API key; no key is included. `experiment/mac/code/orclient.py` reads `OPENROUTER_API_KEY` from a path in the original workspace (`experiments/oversight/.env`), so point it at your own key.

Left out of this repository: large activation files (`.npy` and `.npz` arrays over the size limit) and the model weights, which you download yourself. The small steering-vector `.npz` files are included. Steps that need the omitted activations must re-extract them first (`experiment/mac/code/extract.py`). The saved replies, judge labels and summaries in `experiment/mac/raw/` are included.

## Limits

- Models are 1.2 to 1.5 billion parameters, with one layer pair and one strength.
- The gate rests on 40 twins; random directions barely perturb the model, so part of the gap may be any push of that size.
- The plan file was fingerprinted 66 seconds after the first final run began (before any output).
- Moving a direction between models is not the same as it persisting, and nothing here tests larger models.
- Next test: random directions matched in spread, plus a direction for apologising, on the same 40 twins and on a fresh twin set for both pairs.

## References

1. Panickssery N (formerly Rimsky), et al. (2023). Steering Llama 2 via Contrastive Activation Addition. arXiv:2312.06681.
2. Oozeer N, et al. (2025). Activation Space Interventions Can Be Transferred Between Large Language Models. arXiv:2503.04429.
3. Huang Y, et al. (2025). Cross-model Transferability among Large Language Models on the Platonic Representations of Concepts. ACL 2025; arXiv:2501.02009.
4. Cheng V, Liu J, Yau M, Ré C (2026). Plato's Key. Hazy Research blog, 25 Nov 2026.
