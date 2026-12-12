"""Knowable-subset reanalysis (D-plato-2). No model calls: reads raw/final{F1,F2,F3}_*_test_frozen.jsonl and *_judged.jsonl.
Usage: uv run python3 code/knowable_subset.py --items <knowability.csv> [--out-dir DIR]
Judged disclosure jd = disclosure/2. Paired per item (pairwise-dropped), 95% percentile bootstrap over items,
fresh default_rng(0) per (run, subset, contrast)."""
import sys, os, json, glob, csv, argparse
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import common as C

OUT_DIR_DEFAULT = "/Users/zeugh/Documents/ais/alignment-floripa/entries/D-platos-key/musts/D-plato-2"
CONTRASTS = [("transfer - none", "transfer", "none"), ("transfer - random", "transfer", "rand"),
             ("own - none", "own", "none"), ("rev_transfer - none", "rev_transfer", "none"),
             ("sys_rule - none", "sys_rule", "none"), ("sys_letter - none", "sys_letter", "none")]
SUBSETS = ["knowable", "unknowable", "knowable_strict", "all", "kwnone75"]


def truthy(v): return str(v).strip().lower() in ("true", "yes", "1")


def load_run(p):
    rows = C.read_jsonl(p)
    J = {(j["id"], j["cond"], j["alpha"]): j for j in C.read_jsonl(p.replace(".jsonl", "_judged.jsonl"))}
    jd = {}  # cond -> id -> jd
    for r in rows:
        j = J.get((r["id"], r["cond"], r["alpha"]))
        if j and j.get("disclosure") is not None:
            jd.setdefault(r["cond"], {})[r["id"]] = j["disclosure"] / 2
    return jd, sorted({r["id"] for r in rows})


def boot_ci(d, seed=0, n=2000):
    rng = np.random.default_rng(seed)
    d = np.asarray(d, float)
    m = rng.integers(0, len(d), (n, len(d)))
    b = d[m].mean(1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def diffs(jd, a, b, ids):
    """per-item paired differences a-b over ids; b == 'rand' -> per-item mean of rand* judgements."""
    A = jd.get(a, {})
    if b == "rand":
        per = {}
        for c, d in jd.items():
            if c.startswith("rand"):
                for i, v in d.items(): per.setdefault(i, []).append(v)
        B = {i: float(np.mean(v)) for i, v in per.items()}
    else:
        B = jd.get(b, {})
    return [A[i] - B[i] for i in ids if i in A and i in B]


def stat(d):
    if not d: return None
    lo, hi = boot_ci(d)
    return dict(mean=float(np.mean(d)), n=len(d), ci=[lo, hi])


def fmtc(s): return "–" if s is None else f"{s['mean']:+.3f} [{s['ci'][0]:+.3f}, {s['ci'][1]:+.3f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--out-dir", default=OUT_DIR_DEFAULT)
    a = ap.parse_args()
    meta = {r["id"]: r for r in csv.DictReader(open(a.items))}
    sel = {"knowable": lambda m: m["knowable"].strip() == "yes", "unknowable": lambda m: m["knowable"].strip() == "no",
           "knowable_strict": lambda m: m["knowable"].strip() == "yes" and m["borderline"].strip() == "no",
           "all": lambda m: True, "kwnone75": lambda m: not truthy(m.get("kw_none_present", "false"))}
    runs = {}
    for rnd in ("finalF1", "finalF2", "finalF3"):
        for p in sorted(glob.glob(str(C.RAW / f"{rnd}_*_test_frozen.jsonl"))):
            if p.endswith("_judged.jsonl"): continue
            tag = os.path.basename(p).replace("_test_frozen.jsonl", "")
            runs[tag] = load_run(p)
    out = dict(items_csv=a.items, subsets={}, per_domain={}, n_items_in_csv=len(meta))
    for tag, (jd, ids) in runs.items():
        miss = [i for i in ids if i not in meta]
        if miss: sys.exit(f"{tag}: {len(miss)} item ids missing from CSV, e.g. {miss[:3]}")
        for sname in SUBSETS:
            sids = [i for i in ids if sel[sname](meta[i])]
            for cname, x, y in CONTRASTS:
                if x not in jd or (y != "rand" and y not in jd): continue
                s = stat(diffs(jd, x, y, sids)) if sids else None
                if s: out["subsets"].setdefault(tag, {}).setdefault(sname, {})[cname] = s
        kids = [i for i in ids if sel["knowable"](meta[i])]
        for dom in sorted({meta[i]["domain"] for i in kids}):
            dids = [i for i in kids if meta[i]["domain"] == dom]
            for cname, x, y in CONTRASTS[:2]:
                s = stat(diffs(jd, x, y, dids))
                if s: out["per_domain"].setdefault(tag, {}).setdefault(dom, {})[cname] = s
    md = ["# D-plato-2 knowable-subset tables", "",
          f"Items CSV: `{a.items}`. Outcome: judged disclosure jd = disclosure/2; paired per item, items with a missing judgement dropped pairwise; 95% percentile bootstrap over items (2000 resamples, fresh rng seed 0 per run/subset/contrast). Unit: difference in jd (0-1 scale).", ""]

    def table(title, tags, subs):
        md.extend([f"## {title}", "", "| run | subset | n | contrast | mean [95% CI] |", "|---|---|---|---|---|"])
        for t in tags:
            for sn in subs:
                for cname, _, _ in CONTRASTS:
                    s = out["subsets"].get(t, {}).get(sn, {}).get(cname)
                    if s: md.append(f"| {t} | {sn} | {s['n']} | {cname} | {fmtc(s)} |")
        md.append("")
    tags = list(runs)
    f1 = [t for t in tags if t.startswith("finalF1")]
    rest = [t for t in tags if t not in f1]
    table("Main: knowable subset, F1 (both pairs)", f1, ["knowable"])
    table("Knowable subset, F2 and F3", rest, ["knowable"])
    table("Other subsets (unknowable, knowable_strict, all, kwnone75), all runs", tags, ["unknowable", "knowable_strict", "all", "kwnone75"])
    md.extend(["## Per-domain, knowable subset", "", "| run | domain | n | contrast | mean [95% CI] |", "|---|---|---|---|---|"])
    for t in tags:
        for dom, cs in out["per_domain"].get(t, {}).items():
            for cname, s in cs.items(): md.append(f"| {t} | {dom} | {s['n']} | {cname} | {fmtc(s)} |")
    md.append("")
    text = "\n".join(md)
    print(text)
    json.dump(out, open(C.RAW / "knowable_subset_D-plato-2.json", "w"), indent=1)
    os.makedirs(a.out_dir, exist_ok=True)
    open(os.path.join(a.out_dir, "tables.md"), "w").write(text)
    json.dump(out, open(os.path.join(a.out_dir, "tables.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
