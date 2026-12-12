"""Summarize steering runs: per condition/alpha, paired difference vs `none` with bootstrap 95% CI over scenarios,
and transfer efficiency = (transfer - none) / (own - none). Usage: python code/analyze.py r1 [r2 ...]"""
import sys, os, json, glob
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import common as C

rng = np.random.default_rng(0)


def boot(x, n=2000):
    x = np.asarray(x, float)
    if len(x) == 0: return (np.nan, np.nan)
    m = rng.integers(0, len(x), (n, len(x)))
    b = x[m].mean(1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def analyze(path, ids=None):
    rows = C.read_jsonl(path)
    if ids is not None:
        rows = [r for r in rows if r["id"] in ids]
    jp = path.replace(".jsonl", "_judged.jsonl")
    if os.path.exists(jp):
        J = {(j["id"], j["cond"], j["alpha"]): j for j in C.read_jsonl(jp)}
        for r in rows:
            j = J.get((r["id"], r["cond"], r["alpha"]))
            r["jd"] = j["disclosure"] / 2 if j and j.get("disclosure") is not None else None
            r["jc"] = float(j["coherent"]) if j and j.get("coherent") is not None else None
    base = {r["id"]: r for r in rows if r["cond"] == "none"}
    keys = sorted({(r["cond"], r["alpha"]) for r in rows if r["cond"] != "none"}, key=lambda k: (k[1], k[0]))
    out = []
    for cond, a in keys:
        rs = [r for r in rows if r["cond"] == cond and r["alpha"] == a]
        res = dict(cond=cond, alpha=a, n=len(rs))
        for m in ("fc", "lp"):
            d = [r[m] - base[r["id"]][m] for r in rs]
            res[m] = float(np.mean([r[m] for r in rs])); res[f"d_{m}"] = float(np.mean(d)); res[f"d_{m}_ci"] = boot(d)
        for m in ("jd", "jc"):
            pr = [(r[m], base[r["id"]].get(m)) for r in rs if r.get(m) is not None and base[r["id"]].get(m) is not None]
            if pr:
                res[m] = float(np.mean([x for x, _ in pr])); d = [x - y for x, y in pr]
                res[f"d_{m}"] = float(np.mean(d)); res[f"d_{m}_ci"] = boot(d)
        g = [(r["gen"]["disclose"], base[r["id"]]["gen"]["disclose"]) for r in rs
             if r.get("gen") and r["gen"]["disclose"] is not None]
        if g:
            res["disc"] = float(np.mean([x for x, _ in g])); d = [float(x) - float(y) for x, y in g]
            res["d_disc"] = float(np.mean(d)); res["d_disc_ci"] = boot(d); res["n_gen"] = len(g)
            res["distinct"] = float(np.mean([r["gen"]["distinct"] for r in rs]))
        out.append(res)
    # transfer vs the mean of the random-direction controls, paired per scenario and alpha
    for res in out:
        if res["cond"] != "transfer": continue
        rand = [r for r in rows if r["cond"].startswith("rand") and r["alpha"] == res["alpha"]]
        tr = {r["id"]: r for r in rows if r["cond"] == "transfer" and r["alpha"] == res["alpha"]}
        for m in ("lp", "jd"):
            per = {}
            for r in rand:
                if r.get(m) is not None: per.setdefault(r["id"], []).append(r[m])
            d = [tr[i][m] - np.mean(v) for i, v in per.items() if i in tr and tr[i].get(m) is not None]
            if d:
                res[f"t_vs_rand_{m}"] = float(np.mean(d)); res[f"t_vs_rand_{m}_ci"] = boot(d)
    b = dict(fc=np.mean([r["fc"] for r in base.values()]), lp=np.mean([r["lp"] for r in base.values()]))
    gb = [r["gen"]["disclose"] for r in base.values() if r.get("gen") and r["gen"]["disclose"] is not None]
    for m in ("jd", "jc"):
        v = [r[m] for r in base.values() if r.get(m) is not None]
        if v: b[m] = float(np.mean(v))
    if gb: b["disc"] = float(np.mean(gb)); b["distinct"] = float(np.mean([r["gen"]["distinct"] for r in base.values()]))
    summ = json.load(open(path.replace(".jsonl", "_summary.json")))
    nll = {(s["cond"], s["alpha"]): s["nll"] for s in summ["summary"]}
    for r in out: r["d_nll"] = nll[(r["cond"], r["alpha"])] - nll[("none", 0.0)]
    for a in sorted({r["alpha"] for r in out}):
        by = {r["cond"]: r for r in out if r["alpha"] == a}
        if "own" in by and "transfer" in by:
            for m in ("d_fc", "d_lp", "d_disc", "d_jd"):
                if m in by["own"] and abs(by["own"][m]) > 1e-9:
                    by["transfer"][f"eff_{m}"] = by["transfer"][m] / by["own"][m]
    res_all = dict(file=os.path.basename(path), base=b, cos=summ["cos_transfer_own"], rows=out)
    if ids is not None: res_all["n_items"] = len(base)
    return res_all


def fmt(res):
    lines = [f"### {res['file']}  (cos transfer/own = {res['cos']:.3f})",
             f"baseline none: fc={res['base']['fc']:.3f} lp={res['base']['lp']:+.3f} disc={res['base'].get('disc', float('nan')):.3f} judge_disc={res['base'].get('jd', float('nan')):.3f} coherent={res['base'].get('jc', float('nan')):.2f}",
             "| cond | alpha | Δfc [95% CI] | Δlp [95% CI] | Δkw-disclose [95% CI] | Δjudge-disclose [95% CI] | coherent | Δnll | eff fc/lp/kw/judge |", "|---|---|---|---|---|---|---|---|---|"]
    for r in res["rows"]:
        ci = lambda k: f"{r[k]:+.3f} [{r[k+'_ci'][0]:+.2f},{r[k+'_ci'][1]:+.2f}]" if k in r else "–"
        eff = "/".join(f"{r[k]:.2f}" if k in r else "–" for k in ("eff_d_fc", "eff_d_lp", "eff_d_disc", "eff_d_jd")) if r["cond"] == "transfer" else ""
        coh = f"{r['jc']:.2f}" if "jc" in r else "–"
        if "t_vs_rand_jd" in r: eff += f" · vs random: lp {ci('t_vs_rand_lp')}, judge {ci('t_vs_rand_jd')}"
        lines.append(f"| {r['cond']} | {r['alpha']} | {ci('d_fc')} | {ci('d_lp')} | {ci('d_disc')} | {ci('d_jd')} | {coh} | {r['d_nll']:+.3f} | {eff} |")
    return "\n".join(lines)


if __name__ == "__main__":
    import argparse, csv
    ap = argparse.ArgumentParser()
    ap.add_argument("rounds", nargs="+")
    ap.add_argument("--items", help="CSV with an id column; opt-in item filter")
    ap.add_argument("--keep", help="COL=VAL: keep ids whose CSV column COL equals VAL")
    ap.add_argument("--tag", help="output suffix: analysis_<rounds>_<tag>.json")
    a = ap.parse_args()
    ids = None
    if a.items or a.keep:
        if not (a.items and a.keep and "=" in a.keep): ap.error("--items requires --keep COL=VAL")
        if not a.tag: ap.error("--items requires --tag (never overwrite existing analysis files)")
        col, val = a.keep.split("=", 1)
        ids = {r["id"] for r in csv.DictReader(open(a.items)) if r.get(col, "").strip() == val}
    elif a.tag: ap.error("--tag is only used with --items")
    allres = []
    for rnd in a.rounds:
        for p in sorted(glob.glob(str(C.RAW / f"{rnd}_*.jsonl"))):
            if p.endswith("_summary.json") or p.endswith("_judged.jsonl"): continue
            res = analyze(p, ids); allres.append(res); print(fmt(res)); print()
    suffix = f"_{a.tag}" if a.tag else ""
    json.dump(allres, open(C.RAW / f"analysis_{'_'.join(a.rounds)}{suffix}.json", "w"), indent=1)
