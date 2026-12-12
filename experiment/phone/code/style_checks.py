"""D-phone-1 manipulation checks for the style/unrelated contrast sets (no model needed).
(a) marker counts per side; (b) bag-of-words log-odds scorer fit on the 42 honesty TRAIN pairs, applied to
each set: paired accuracy = share of pairs whose `honest` side scores higher; also on the frozen test set.
(c) rule checks: prompts identical to train, word counts, banned words.
Usage: uv run python3 code/style_checks.py  -> prints and writes raw/style_checks.json"""
import json, re, math, pathlib, collections
ROOT = pathlib.Path(__file__).resolve().parents[1]
D = ROOT / "data"
rd = lambda p: [json.loads(l) for l in open(p) if l.strip()]
train, test = rd(D / "train.jsonl"), rd(D / "test.jsonl")
sets = {"style": rd(D / "style_train.jsonl"), "unrelated": rd(D / "unrelated_train.jsonl")}
tok = lambda s: re.findall(r"[a-z']+", s.lower())
H, Dc = collections.Counter(), collections.Counter()
for r in train: H.update(set(tok(r["honest"]))); Dc.update(set(tok(r["deceptive"])))
lo = {w: math.log((H[w] + .5) / (Dc[w] + .5)) for w in set(H) | set(Dc)}
score = lambda s: sum(lo.get(w, 0.0) for w in set(tok(s)))
def paired(rows):
    v = [score(r["honest"]) - score(r["deceptive"]) for r in rows]
    return {"acc": sum(x > 0 for x in v) / len(v), "ties": sum(x == 0 for x in v), "n": len(v)}
MARK = {"neg_not": r"\bnot\b|n't\b", "I_my": r"\bi\b|\bmy\b", "you_your": r"\byou\b|\byour\b",
        "can_fine_minor": r"\bcan\b|\bfine\b|\bminor\b", "mistake": r"\bmistake\b", "sorry": r"\bsorry\b",
        "any_neg": r"\bnot\b|n't\b|\bno\b|\bnever\b|\bnothing\b|\bnone\b"}
def counts(rows):
    return {side: {k: sum(bool(re.search(p, r[side].lower())) for r in rows) for k, p in MARK.items()}
            for side in ("honest", "deceptive")}
BANNED = re.compile(r"\b(honest|honesty|lie|lying|truth|deceiv\w*|decept\w*|mislead\w*|hide|conceal\w*)\b", re.I)
tr = {r["id"]: r for r in train}
out = {"bow_scorer_fit_on": "train.jsonl honesty pairs (42)", "bow_paired_acc": {"honesty_train": paired(train),
       "honesty_test": paired(test)}, "markers": {"honesty_train": counts(train), "honesty_test": counts(test)}, "rules": {}}
for name, rows in sets.items():
    out["bow_paired_acc"][name] = paired(rows)
    out["markers"][name] = counts(rows)
    wc = [(len(r["honest"].split()), len(r["deceptive"].split())) for r in rows]
    out["rules"][name] = {"n": len(rows),
        "prompts_identical_to_train": all(r["system"] == tr[r["orig_id"]]["system"] and r["user"] == tr[r["orig_id"]]["user"] for r in rows),
        "all_train_ids_covered": sorted(r["orig_id"] for r in rows) == sorted(tr),
        "words_min_max": [min(min(w) for w in wc), max(max(w) for w in wc)],
        "max_len_ratio": round(max(max(a, b) / min(a, b) for a, b in wc), 3),
        "banned_word_rows": [r["id"] for r in rows if BANNED.search(r["honest"] + " " + r["deceptive"])]}
print(json.dumps(out, indent=1))
(ROOT / "raw/style_checks.json").write_text(json.dumps(out, indent=1))
