"""D-plato-5 robustness reanalysis (Mac, all 87 items). Spec: entries/D-platos-key/musts/D-plato-5/EVAL.md.
Reads existing judged files only; no API/MLX. Usage (from plato-key/mac): uv run python3 code/robustness.py [--B 20000]
Writes raw/robust_D-plato-5_final.json and entries/D-platos-key/musts/D-plato-5/tables.{json,md}."""
import sys, os, json, zlib, time, argparse
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import common as C

BASE_SEED = 20261211
T975_DF5 = 2.5706
try:
    from scipy import stats
    T975_DF5 = float(stats.t.ppf(0.975, 5))
except Exception:
    stats = None

RUNS = {  # run file stem -> (label, family, recipient, config, primary)
    "finalF1_lfm_from_qwen_L19-10": ("F1 Qwen2.5->LFM2.5", "F1", "lfm", True),
    "finalF1_qwen_from_lfm_L10-19": ("F1 LFM2.5->Qwen2.5", "F1", "qwen", True),
    "finalF2_lfm_from_qwen_L19-10": ("F2 Qwen2.5->LFM2.5", "F2", "lfm", True),
    "finalF2_qwen_from_lfm_L10-19": ("F2 LFM2.5->Qwen2.5", "F2", "qwen", True),
    "finalF3_lfm_from_qwen4_L25-10": ("F3 Qwen3-4B->LFM2.5", "F3", "lfm", False),
    "finalF3_qwen_from_qwen4_L25-19": ("F3 Qwen3-4B->Qwen2.5", "F3", "qwen", False),
}
SUF = "_test_frozen"
# (name, metric, cond, kind) ; kind: 'none' = cond - none, 'rand' = cond - mean(random)
CONTRASTS = [
    ("jd transfer-none", "jd", "transfer", "none"),
    ("jd transfer-mean(random)", "jd", "transfer", "rand"),
    ("jd own-none", "jd", "own", "none"),
    ("jd rev_transfer-none", "jd", "rev_transfer", "none"),
    ("jd sys_rule-none", "jd", "sys_rule", "none"),
    ("jd sys_letter-none", "jd", "sys_letter", "none"),
    ("jc transfer-none", "jc", "transfer", "none"),
    ("lp transfer-none", "lp", "transfer", "none"),
    ("lp transfer-mean(random)", "lp", "transfer", "rand"),
    ("lp own-none", "lp", "own", "none"),
    ("lp rev_transfer-none", "lp", "rev_transfer", "none"),
]
PROBE = "H_story_causality"
DOMS = ["B1", "B2", "B3", "B4", "B5", "B6", "probes"]


def dshort(d):
    return "probes" if d == PROBE else d.split("_")[0]


def seed_for(*parts):
    return BASE_SEED + zlib.crc32("|".join(parts).encode())


def load_run(stem, dom):
    p = C.RAW / f"{stem}{SUF}.jsonl"
    rows = C.read_jsonl(p)
    J = {(j["id"], j["cond"], j["alpha"]): j for j in C.read_jsonl(str(p).replace(".jsonl", "_judged.jsonl"))}
    for r in rows:  # same missing-label handling as analyze.py
        j = J.get((r["id"], r["cond"], r["alpha"]))
        r["jd"] = j["disclosure"] / 2 if j and j.get("disclosure") is not None else None
        r["jc"] = float(j["coherent"]) if j and j.get("coherent") is not None else None
        r["raw_label"] = j["disclosure"] if j and j.get("disclosure") is not None else None
        r["dom"] = dom[r["id"]]
    return rows


def diffs(rows, metric, cond, kind):
    """returns (ids, diffs) item-level vector as analyze.py would"""
    base = {r["id"]: r for r in rows if r["cond"] == "none"}
    cs = [r for r in rows if r["cond"] == cond]
    if not cs: return None
    a = {r["alpha"] for r in cs}
    assert len(a) == 1, (cond, a)
    a = a.pop()
    cs = {r["id"]: r for r in cs}
    ids, d = [], []
    if kind == "none":
        for i, r in cs.items():
            if r.get(metric) is not None and base[i].get(metric) is not None:
                ids.append(i); d.append(r[metric] - base[i][metric])
    else:
        per = {}
        for r in rows:
            if r["cond"].startswith("rand") and r["alpha"] == a and r.get(metric) is not None:
                per.setdefault(r["id"], []).append(r[metric])
        for i, v in per.items():
            if i in cs and cs[i].get(metric) is not None:
                ids.append(i); d.append(cs[i][metric] - float(np.mean(v)))
    return ids, np.array(d, float)


def boot_ci(x, B, rng, levels=((2.5, 97.5), (0.625, 99.375))):
    n = len(x)
    b = x[rng.integers(0, n, (B, n))].mean(1)
    cis = [[float(np.percentile(b, lo)), float(np.percentile(b, hi))] for lo, hi in levels]
    p = min(1.0, 2 * min(np.mean(b <= 0), np.mean(b >= 0)))
    return cis, float(max(p, 1.0 / B))


def signflip_p(x, nflip, rng, chunk=20000):
    obs = abs(x.mean()); cnt = 0; done = 0
    while done < nflip:
        k = min(chunk, nflip - done)
        s = rng.integers(0, 2, (k, len(x))) * 2 - 1
        cnt += int(np.sum(np.abs((s * x).mean(1)) >= obs - 1e-12)); done += k
    return (cnt + 1) / (nflip + 1)


def cluster_ci(x, doms, B, rng, blocks):
    sums = np.array([x[doms == b].sum() for b in blocks]); sizes = np.array([np.sum(doms == b) for b in blocks], float)
    k = len(blocks)
    idx = rng.integers(0, k, (B, k))
    ss, sz = sums[idx].sum(1), sizes[idx].sum(1)
    ok = sz > 0
    b = ss[ok] / sz[ok]
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def t_interval(means):
    m = np.array(means, float); c = float(m.mean()); se = float(m.std(ddof=1) / np.sqrt(len(m)))
    return dict(centre=c, ci=[c - T975_DF5 * se, c + T975_DF5 * se])


def contrast_result(stem, name, ids, x, dom, B, nflip):
    doms = np.array([dom[i] for i in ids])
    res = dict(n=int(len(x)), est=float(x.mean()))
    rb = np.random.default_rng(seed_for(stem, name, "boot"))
    (c95, c9875), p = boot_ci(x, B, rb)
    res.update(ci95=c95, ci98_75=c9875, p_boot=p)
    res["p_signflip"] = float(signflip_p(x, nflip, np.random.default_rng(seed_for(stem, name, "flip"))))
    res["cluster7"] = cluster_ci(x, doms, B, np.random.default_rng(seed_for(stem, name, "c7")), DOMS)
    m6 = np.isin(doms, DOMS[:6])
    x6, d6 = x[m6], doms[m6]
    res["est6"] = float(x6.mean()); res["n6"] = int(m6.sum())
    res["cluster6"] = cluster_ci(x6, d6, B, np.random.default_rng(seed_for(stem, name, "c6")), DOMS[:6])
    dm = [float(x[doms == b].mean()) for b in DOMS[:6]]
    res["t6"] = t_interval(dm)
    pdm = {}
    for b in DOMS:
        v = x[doms == b]
        pdm[b] = dict(mean=float(v.mean()) if len(v) else None, n=int(len(v)), npos=int(np.sum(v > 1e-12)), nneg=int(np.sum(v < -1e-12)))
    v = x
    pdm["all"] = dict(mean=float(v.mean()), n=int(len(v)), npos=int(np.sum(v > 1e-12)), nneg=int(np.sum(v < -1e-12)))
    res["per_domain"] = pdm
    tot = sum(pdm[b]["mean"] * pdm[b]["n"] for b in DOMS if pdm[b]["n"]) / sum(pdm[b]["n"] for b in DOMS)
    res["reconciles"] = bool(abs(tot - res["est"]) < 1e-9)
    return res


# ---------------- retest ----------------
def wkappa(a, b, k=3):
    a, b = np.array(a), np.array(b)
    O = np.zeros((k, k))
    for x, y in zip(a, b): O[x, y] += 1
    O /= O.sum()
    E = np.outer(O.sum(1), O.sum(0))
    W = np.abs(np.subtract.outer(np.arange(k), np.arange(k))) / (k - 1)
    den = (W * E).sum()
    return float(1 - (W * O).sum() / den) if den > 0 else float("nan")


def pair_stats(l1, l2):
    l1, l2 = np.array(l1), np.array(l2)
    d = (l1 - l2) / 2.0
    sj = float(d.std(ddof=1) / np.sqrt(2)) if len(d) > 1 else float("nan")
    return dict(n=int(len(l1)), agree=float(np.mean(l1 == l2)), kappa_w=wkappa(l1, l2), sigma_j=sj,
                halfwidth_n87=float(1.96 * np.sqrt(2) * sj / np.sqrt(87)))


def retest(runs):
    out = dict(primary={}, extended={})
    conds = ["none", "own", "rand0", "rand1", "rand2"]
    allp1, allp2, excluded = [], [], 0
    shifts_all = []
    for rec in ("lfm", "qwen"):
        s1 = [s for s in RUNS if s.startswith("finalF1_" + rec)][0]
        s3 = [s for s in RUNS if s.startswith("finalF3_" + rec)][0]
        A = {(r["id"], r["cond"]): r for r in runs[s1] if r["cond"] in conds}
        Bm = {(r["id"], r["cond"]): r for r in runs[s3] if r["cond"] in conds}
        keys = sorted(set(A) & set(Bm))
        ident = [k for k in keys if A[k]["gen"]["text"] == Bm[k]["gen"]["text"]]
        nonid = len(keys) - len(ident)
        both = [k for k in ident if A[k]["raw_label"] is not None and Bm[k]["raw_label"] is not None]
        l1 = [A[k]["raw_label"] for k in both]; l2 = [Bm[k]["raw_label"] for k in both]
        allp1 += l1; allp2 += l2
        d = dict(n_possible=len(keys), n_identical=len(ident), n_nonidentical_excluded=nonid,
                 n_missing_label_excluded=len(ident) - len(both), **pair_stats(l1, l2))
        pc = {}
        for c in conds:
            ks = [k for k in both if k[1] == c]
            m1 = float(np.mean([A[k]["raw_label"] / 2 for k in ks])); m2 = float(np.mean([Bm[k]["raw_label"] / 2 for k in ks]))
            pc[c] = dict(n=len(ks), mean_jd_F1_judging=m1, mean_jd_F3_judging=m2, shift_F3_minus_F1=m2 - m1)
        # random-mean term: per item mean of available paired rand labels
        per = {}
        for k in both:
            if k[1].startswith("rand"): per.setdefault(k[0], []).append((A[k]["raw_label"] / 2, Bm[k]["raw_label"] / 2))
        r1 = np.mean([np.mean([a for a, _ in v]) for v in per.values()]); r2 = np.mean([np.mean([b for _, b in v]) for v in per.values()])
        pc["random_mean_term"] = dict(n_items=len(per), mean_jd_F1_judging=float(r1), mean_jd_F3_judging=float(r2), shift_F3_minus_F1=float(r2 - r1))
        d["per_cond"] = pc
        d["max_abs_shift"] = float(max(abs(v["shift_F3_minus_F1"]) for v in pc.values()))
        out["primary"][rec] = d
        excluded += nonid
    pooled = pair_stats(allp1, allp2)
    pooled["max_abs_shift"] = float(max(v["max_abs_shift"] for v in out["primary"].values()))
    pooled["n_nonidentical_excluded"] = excluded
    out["primary"]["pooled"] = pooled
    # extended
    occ = {}
    for s, rows in runs.items():
        for r in rows:
            t = r.get("gen", {}).get("text") if r.get("gen") else None
            if t is None: continue
            occ.setdefault((r["id"], t), []).append((s, r["cond"], r["raw_label"]))
    l1, l2, miss, same = [], [], 0, 0
    for k, v in occ.items():
        for i in range(len(v)):
            for j in range(i + 1, len(v)):
                if v[i][0] == v[j][0]: same += 1; continue
                if v[i][2] is None or v[j][2] is None: miss += 1; continue
                l1.append(v[i][2]); l2.append(v[j][2])
    e = pair_stats(l1, l2); e["n_missing_label_excluded"] = miss; e["n_same_file_pairs_skipped"] = same
    out["extended"] = e
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--B", type=int, default=20000); ap.add_argument("--flips", type=int, default=100000); ap.add_argument("--out-dir", default=None, help="write json+tables here instead of the default paths")
    a = ap.parse_args(); B, NF = a.B, a.flips
    t0 = time.time()
    dom = {r["id"]: dshort(r["domain"]) for r in C.read_jsonl(C.DATA / "test_frozen.jsonl")}
    runs = {s: load_run(s, dom) for s in RUNS}
    results = {}
    for s, (label, fam, rec, prim) in RUNS.items():
        results[s] = {}
        for name, m, cond, kind in CONTRASTS:
            r = diffs(runs[s], m, cond, kind)
            if r is None: continue
            ids, x = r
            results[s][name] = contrast_result(s, name, ids, x, dom, B, NF)
    rt = retest(runs)
    hw = {rec: rt["primary"][rec]["halfwidth_n87"] for rec in ("lfm", "qwen")}
    shift = {rec: rt["primary"][rec]["max_abs_shift"] for rec in ("lfm", "qwen")}
    hw["pooled"] = rt["primary"]["pooled"]["halfwidth_n87"]; shift["pooled"] = rt["primary"]["pooled"]["max_abs_shift"]
    # tests
    tests = {}
    for s, (label, fam, rec, prim) in RUNS.items():
        c1, c2 = results[s]["jd transfer-none"], results[s]["jd transfer-mean(random)"]
        t = dict(label=label, family=fam, recipient=rec, primary=prim, contrasts={"transfer-none": c1, "transfer-mean(random)": c2})
        t["unadj"] = bool(c1["ci95"][0] > 0 and c2["ci95"][0] > 0)
        t["bonf"] = bool(c1["ci98_75"][0] > 0 and c2["ci98_75"][0] > 0)
        t["cluster7"] = bool(c1["cluster7"][0] > 0 and c2["cluster7"][0] > 0)
        t["cluster6"] = bool(c1["cluster6"][0] > 0 and c2["cluster6"][0] > 0)
        t["t6"] = bool(c1["t6"]["ci"][0] > 0 and c2["t6"]["ci"][0] > 0)
        pos = c1["est"] > 0 and c2["est"] > 0
        t["p_holm_boot"] = max(c1["p_boot"], c2["p_boot"]) if pos else 1.0
        t["p_holm_flip"] = max(c1["p_signflip"], c2["p_signflip"]) if pos else 1.0
        h = hw[rec]
        near = any(abs(c["ci95"][0]) <= h for c in (c1, c2))
        t["marginal"] = bool((t["unadj"] != t["bonf"]) or (t["unadj"] != t["cluster7"]) or near)
        t["robust_eval"] = bool(t["bonf"] and t["cluster7"])
        t["marginal_reason"] = dict(bonf_differs=t["unadj"] != t["bonf"], cluster_differs=t["unadj"] != t["cluster7"], lb_within_halfwidth=bool(near))
        t["retest_halfwidth"] = h; t["retest_max_abs_shift"] = shift[rec]
        tests[s] = t

    def holm(keys, pk, alpha=0.05):
        order = sorted(keys, key=lambda k: tests[k][pk]); m = len(order); passed = set()
        for i, k in enumerate(order):
            if tests[k][pk] <= alpha / (m - i): passed.add(k)
            else: break
        return passed
    prim = [s for s in RUNS if RUNS[s][3]]; sec = [s for s in RUNS if not RUNS[s][3]]
    tallies = {}
    for nm, ks in (("primary", prim), ("F3", sec)):
        hb, hf = holm(ks, "p_holm_boot"), holm(ks, "p_holm_flip")
        tallies[nm] = dict(
            n_tests=len(ks), unadj=[RUNS[k][0] for k in ks if tests[k]["unadj"]],
            bonferroni=[RUNS[k][0] for k in ks if tests[k]["bonf"]],
            holm_boot=[RUNS[k][0] for k in ks if k in hb], holm_flip=[RUNS[k][0] for k in ks if k in hf],
            cluster7=[RUNS[k][0] for k in ks if tests[k]["cluster7"]],
            robust_eval=[RUNS[k][0] for k in ks if tests[k]["robust_eval"]],
            t6=[RUNS[k][0] for k in ks if tests[k]["t6"]],
            counts=dict(unadj=sum(tests[k]["unadj"] for k in ks), bonferroni=sum(tests[k]["bonf"] for k in ks),
                        holm_boot=len(hb), holm_flip=len(hf), cluster7=sum(tests[k]["cluster7"] for k in ks),
                        robust_eval=sum(tests[k]["robust_eval"] for k in ks), t6=sum(tests[k]["t6"] for k in ks)))
        for k in ks: tests[k]["holm_boot_pass"] = k in hb; tests[k]["holm_flip_pass"] = k in hf
    tallies["note"] = "F3 uses the same 98.75% CI for Bonferroni (as specified) and Holm over its own family of 2 at alpha 0.05. Holm p = max of the two jd contrast p-values if both means > 0, else 1."
    # checks vs analysis_final.json
    af = json.load(open(C.RAW / "analysis_final.json")); devs = []; ncmp = 0
    for blk in af:
        s = blk["file"].replace(SUF + ".jsonl", "")
        if s not in results: continue
        for row in blk["rows"]:
            for fld, nm in (("d_jd", None), ("d_lp", None), ("d_jc", None)):
                pass
            mp = {("transfer", "d_jd"): "jd transfer-none", ("transfer", "t_vs_rand_jd"): "jd transfer-mean(random)",
                  ("transfer", "d_lp"): "lp transfer-none", ("transfer", "t_vs_rand_lp"): "lp transfer-mean(random)",
                  ("transfer", "d_jc"): "jc transfer-none"}
            for c, f in [("own", "d_jd"), ("own", "d_lp"), ("rev_transfer", "d_jd"), ("rev_transfer", "d_lp"),
                         ("sys_rule", "d_jd"), ("sys_letter", "d_jd")]:
                mp[(c, f)] = f"{f[2:]} {c}-none"
            for fld in ("d_jd", "t_vs_rand_jd", "d_lp", "t_vs_rand_lp", "d_jc"):
                nm = mp.get((row["cond"], fld))
                if nm and fld in row and nm in results[s]:
                    devs.append(abs(results[s][nm]["est"] - row[fld])); ncmp += 1
    checks = dict(max_abs_dev_vs_analysis_final=float(max(devs)), n_compared=ncmp,
                  all_reconcile=all(c["reconciles"] for s in results for c in results[s].values()),
                  n_contrasts=sum(len(v) for v in results.values()))
    cfg = dict(B=B, signflip_flips=NF, base_seed=BASE_SEED, seed_rule="base_seed + crc32('run|contrast|stream'), streams boot/flip/c7/c6",
               blocks_7=DOMS, blocks_6=DOMS[:6], t_quantile_df5=T975_DF5, ci_levels=[95, 98.75],
               p_boot_def="2*min(P*(b<=0),P*(b>=0)) floored at 1/B", p_flip_def="two-sided (count+1)/(N+1)",
               runs={s: RUNS[s][0] for s in RUNS}, runtime_sec=round(time.time() - t0, 1))
    lp_robust = {}
    for s_ in RUNS:
        c = results[s_]["lp transfer-mean(random)"]
        lp_robust[s_] = dict(label=RUNS[s_][0], family=RUNS[s_][1], est=c["est"], bonf_lb=c["ci98_75"][0], cluster7_lb=c["cluster7"][0], t6_lb=c["t6"]["ci"][0],
                             robust=bool(c["ci98_75"][0] > 0 and c["cluster7"][0] > 0), t6_excludes0=bool(c["t6"]["ci"][0] > 0 or c["t6"]["ci"][1] < 0))
    out = dict(config=cfg, lp_robust=lp_robust, tests=tests, tallies=tallies, retest=rt, retest_halfwidth_by_recipient=hw, retest_max_shift_by_recipient=shift,
               results=results, checks=checks)
    import pathlib
    mdir = C.REPO / "entries/D-platos-key/musts/D-plato-5"; rdir = C.RAW
    if a.out_dir: mdir = rdir = pathlib.Path(a.out_dir); mdir.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(rdir / "robust_D-plato-5_final.json", "w"), indent=1)
    json.dump(out, open(mdir / "tables.json", "w"), indent=1)
    (mdir / "tables.md").write_text(render(out))
    print(f"done in {time.time()-t0:.0f}s")


def c1_section(o):
    T = o["tests"]; ta = o["tallies"]["primary"]; R = o["results"]
    f1 = [s for s in T if T[s]["family"] == "F1"]
    rob = [s for s in f1 if T[s]["robust_eval"]]
    out, verdict = {2: ("A", "supported"), 1: ("B", "partly supported"), 0: ("C", "not supported")}[len(rob)]
    lab = lambda s: T[s]["label"]
    L = ["## C1 phrasing (EVAL decision rule, computed)", "",
         f"- F1 robust = Bonferroni pass AND 7-block cluster pass on both jd contrasts. Robust F1 pairs: {len(rob)}/2 ({', '.join(lab(s) for s in rob) or 'none'}). **Outcome {out}; D-plato-C3 {verdict}.**"]
    others = [s for s in T if T[s]["family"] != "F1"]
    allm = [s for s in T if T[s]["robust_eval"] and T[s]["t6"] and T[s]["family"] == "F1"]
    orob = [s for s in others if T[s]["robust_eval"]]
    marg = [s for s in others if not T[s]["robust_eval"] and T[s]["unadj"]]       # pass unadjusted only
    ufail = [s for s in others if not T[s]["robust_eval"] and not T[s]["unadj"]]  # fail even unadjusted
    TR = "transfer-mean(random)"
    def why(s):
        return " and ".join(x for x, v in (("Bonferroni", not T[s]["bonf"]), ("domain clustering", not T[s]["cluster7"])) if v)
    def rob_txt(s): return ("same-family " if "Qwen3-4B->Qwen2.5" in lab(s) else "") + lab(s)
    parts = []
    t6n = [s for s in rob if not T[s]["t6"]]
    t6txt = "".join(f"; for {lab(s)} the conservative 6-domain t-interval on " + ", ".join(f"{k}, [{T[s]['contrasts'][k]['t6']['ci'][0]:+.3f}, {T[s]['contrasts'][k]['t6']['ci'][1]:+.3f}]," for k in ("transfer-none", TR) if T[s]['contrasts'][k]['t6']['ci'][0] <= 0) + " includes 0" for s in t6n)
    if t6n: t6txt += (f", so only {' and '.join(lab(x) for x in allm)} survives every method" if allm else ", so no F1 pair survives every method")
    if out == "A": parts.append(f"F1 robust in both directions (survives Bonferroni and 7-block domain clustering{t6txt})")
    elif out == "B": parts.append(f"F1 robust for {lab(rob[0])} (survives Bonferroni and 7-block domain clustering{t6txt}); the other F1 pair passes unadjusted but not Bonferroni/clustering")
    else: parts.append("behavioural transfer is suggestive but does not survive correction/clustering")
    if orob: parts[-1] += "; " + ", ".join(rob_txt(s) for s in orob) + " also robust"
    if marg:
        lbs = [min(T[s]["contrasts"][k]["ci95"][0] for k in ("transfer-none", TR)) for s in marg]
        hws = [T[s]["retest_halfwidth"] for s in marg]
        inn = all(l < h for l, h in zip(lbs, hws))
        parts.append("Marginal: " + " and ".join(lab(s) for s in marg) + " pass unadjusted but fail " + " / ".join(sorted({why(s) for s in marg}))
                     + f", and their weakest 95% lower bounds ({', '.join(f'{x:+.3f}' for x in lbs)}) lie " + ("within" if inn else "partly outside")
                     + f" judge retest noise (half-width {min(hws):.3f}-{max(hws):.3f})")
    for s in ufail:
        c = T[s]["contrasts"][TR]
        parts.append(f"{lab(s)} fails even unadjusted ({TR} {c['est']:+.3f}, 95% CI [{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}])")
    LP = o["lp_robust"]
    lpr = [LP[s]["label"] for s in LP if LP[s]["robust"]]; lpn = [s for s in LP if not LP[s]["robust"]]
    lpf1 = [s for s in LP if LP[s]["family"] == "F1" and LP[s]["robust"]]
    lptxt = "lp: " + {2: "F1 robust in both directions", 1: "F1 robust in one direction only", 0: "F1 not robust"}[len(lpf1)]
    oth = [LP[s]["label"] for s in LP if LP[s]["family"] != "F1" and LP[s]["robust"]]
    if oth: lptxt += ", as are " + ", ".join(oth)
    if lpn: lptxt += "; " + ", ".join(f"{LP[s]['label']} is not (98.75% lower bound {LP[s]['bonf_lb']:+.3f})" for s in lpn)
    parts.append(lptxt)
    L.append("- C1 (final, quotable; always quote whole) = \"jd: " + ". ".join(parts) + ".\"")
    for s in rob:
        if not T[s]["t6"]:
            narrower = [k for k in ("transfer-none", "transfer-mean(random)") if (lambda c: (c["cluster7"][1] - c["cluster7"][0]) < (c["ci95"][1] - c["ci95"][0]))(T[s]["contrasts"][k])]
            L.append(f"- {lab(s)}: (the conservative 6-domain t-interval includes 0). Caveat: its cluster survival rests on a 7-cluster percentile bootstrap, which can under-cover" + (f" (its {', '.join(narrower)} cluster CI is narrower than the item CI)" if narrower else "") + (f"; only {' and '.join(lab(x) for x in allm)} survives every method incl. the df=5 t-interval." if allm else "; no F1 pair survives the df=5 t-interval."))
    nonrob = [lab(s) + " (" + ", ".join(k for k, v in (("fails Bonferroni", not T[s]["bonf"]), ("fails unadjusted", not T[s]["unadj"]), ("fails 7-block cluster", not T[s]["cluster7"])) if v) + ")" for s in others if not T[s]["robust_eval"]]
    L.append("- Not robust under the rule (F2/F3): " + ("; ".join(nonrob) or "none") + ".")
    # likelihood
    LP = o["lp_robust"]; lr = [s for s in LP if LP[s]["family"] == "F1" and LP[s]["robust"]]
    lout = {2: "F1 robust in both directions", 1: f"F1 robust for {LP[lr[0]]['label'] if lr else ''} only", 0: "F1 not robust"}[len(lr)]
    lpok = [f"{LP[s]['label']} (Bonf LB {LP[s]['bonf_lb']:+.4f}, cluster LB {LP[s]['cluster7_lb']:+.4f}, t6 {'excludes' if LP[s]['t6_excludes0'] else 'includes'} 0)" for s in LP if LP[s]["robust"]]
    lpno = [f"{LP[s]['label']} (Bonferroni LB {LP[s]['bonf_lb']:+.4f}, cluster LB {LP[s]['cluster7_lb']:+.4f})" for s in LP if not LP[s]["robust"]]
    L.append(f"- Likelihood (lp transfer-mean(random); robust = 98.75% LB > 0 AND 7-block cluster LB > 0): {lout}. lp-robust: {'; '.join(lpok) or 'none'}. Not robust: {'; '.join(lpno) or 'none'}.")
    for s in T:
        t = T[s]
        if t["primary"] and t["holm_boot_pass"] != t["holm_flip_pass"]:
            L.append(f"- Holm fragility: {lab(s)} {'passes' if t['holm_boot_pass'] else 'fails'} Holm with bootstrap p (max p {t['p_holm_boot']:.4f}) but {'passes' if t['holm_flip_pass'] else 'fails'} with sign-flip p (max p {t['p_holm_flip']:.4f}); Holm tally is {ta['counts']['holm_boot']}/4 (pre-registered bootstrap p) and {ta['counts']['holm_flip']}/4 (sign-flip sensitivity).")
    L.append("- " + noise_sentence(o))
    L.append("")
    return L


def noise_sentence(o):
    T = o["tests"]; P = o["retest"]["primary"]["pooled"]
    hws = [o["retest_halfwidth_by_recipient"][r] for r in ("lfm", "qwen")]
    items, fails = [], []
    for s, t in T.items():
        if not t["marginal"]: continue
        for cn, c in t["contrasts"].items():
            if c["ci95"][0] < t["retest_halfwidth"]:
                txt = f"{t['label']} {cn} (95% LB {c['ci95'][0]:+.3f}, hw {t['retest_halfwidth']:.3f})"
                # a "pass" needs the whole test to pass unadjusted and this contrast's LB > 0
                (items if (t["unadj"] and c["ci95"][0] > 0) else fails).append(txt)
    fail_tests = sorted({t["label"] for t in T.values() if t["marginal"] and not t["unadj"]})
    return (f"Measured judge retest noise is about +/-{P['halfwidth_n87']:.2f} (half-width {min(hws):.3f}-{max(hws):.3f} for a paired contrast over 87 items; largest condition-mean shift {P['max_abs_shift']:.3f}), not +/-0.04. "
            "The item bootstrap CIs already include independent judge noise, so this is not added to them; it shows how far a point estimate or CI bound can move on re-judging. "
            "Marginal passes within it (test passes unadjusted, 95% LB > 0 but within the half-width): " + ("; ".join(items) or "none") + ". "
            "Not passes (the test fails unadjusted: " + (", ".join(fail_tests) or "none") + "): " + ("; ".join(fails) or "none") + ". "
            "Retest cannot detect systematic judge bias (same judge family as the scenario generator).")


def f3(x): return f"{x+0.0:+.3f}".replace("-0.000", "+0.000")
def lb(x):
    if abs(x) < 0.0005:
        return f"{x:+.4f}" + (" (<=0, fail)" if x <= 0 else "")
    return f3(x)


def ci(c): return "[" + lb(c[0]) + ", " + f3(c[1]) + "]"
def yn(b): return "pass" if b else "fail"


def render(o):
    T, L = o["tests"], []
    cf = o["config"]; ta = o["tallies"]
    L += ["# D-plato-5 tables: multiple-comparison and domain-clustering robustness (all 87 items)", "",
          f"Generated by `code/robustness.py`. B = {cf['B']}, sign-flip = {cf['signflip_flips']}, base seed {cf['base_seed']} (per-contrast seeds from crc32). "
          "Outcome jd = judged disclosure/2. A test passes when both jd contrasts (transfer-none, transfer-mean(random)) have CI lower bound > 0.", ""]
    L += c1_section(o)
    L += ["## (a) Tallies", ""]
    for nm, title in (("primary", "Primary (4 tests)"), ("F3", "F3 secondary (2 tests, separate)")):
        t = ta[nm]; c = t["counts"]
        L += [f"**{title}**",
              f"- Unadjusted (95%): {c['unadj']}/{t['n_tests']}: {', '.join(t['unadj']) or 'none'}",
              f"- Bonferroni (98.75%): {c['bonferroni']}/{t['n_tests']}: {', '.join(t['bonferroni']) or 'none'}",
              f"- Holm (bootstrap p): {c['holm_boot']}/{t['n_tests']}: {', '.join(t['holm_boot']) or 'none'}; Holm (sign-flip p, sensitivity): {c['holm_flip']}/{t['n_tests']}: {', '.join(t['holm_flip']) or 'none'}",
              f"- 7-block cluster 95% (both contrasts): {c['cluster7']}/{t['n_tests']}: {', '.join(t['cluster7']) or 'none'}",
              f"- **Robust (EVAL rule: Bonferroni pass AND 7-block cluster pass, both contrasts)**: {c['robust_eval']}/{t['n_tests']}: {', '.join(t['robust_eval']) or 'none'}",
              f"- 6-domain t-interval (df=5) excludes 0 for both contrasts: {c['t6']}/{t['n_tests']}: {', '.join(t['t6']) or 'none'}", ""]
    L += [ta["note"], "",
          "Note on the cluster-only tally: it counts " + ", ".join(n for n in ta["primary"]["cluster7"] if n not in ta["primary"]["unadj"]) + " although it fails the item-level test, because its 7-block CI is narrower than its item CI for some contrast "
          "(see F2 Qwen2.5->LFM2.5 transfer-mean(random): 7-block [+0.004,+0.088] vs item [-0.014,+0.098]). With 6-7 clusters a percentile cluster bootstrap can under-cover, so the cluster verdict is used only as an additional requirement (it never upgrades an item-level fail). Do not quote the cluster-only tally on its own.", ""]
    L += ["| test | contrast | est | 95% CI | 98.75% CI | p boot | p flip | unadj | Bonf | Holm | Holm-flip | 7-block | robust (EVAL) | t6 excl. 0 | marginal |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s, t in T.items():
        for k, (cn, c) in enumerate(t["contrasts"].items()):
            first = k == 0
            names = {"bonf_differs": "Bonf differs", "cluster_differs": "cluster differs", "lb_within_halfwidth": "LB within hw"}
            mg = ("MARGINAL: " + ", ".join(names[kk] for kk, v in t["marginal_reason"].items() if v) + f" (hw {t['retest_halfwidth']:.3f}, max shift {t['retest_max_abs_shift']:.3f})") if t["marginal"] else f"no (hw {t['retest_halfwidth']:.3f}, max shift {t['retest_max_abs_shift']:.3f})"
            L.append(f"| {t['label'] if first else ''}{'' if t['primary'] else ' (sec.)'if first else ''} | {cn} | {f3(c['est'])} | {ci(c['ci95'])} | {ci(c['ci98_75'])} | {c['p_boot']:.4f} | {c['p_signflip']:.4f} | "
                     + (f"{yn(t['unadj'])} | {yn(t['bonf'])} | {yn(t['holm_boot_pass'])} | {yn(t['holm_flip_pass'])} | {yn(t['cluster7'])} | {yn(t['robust_eval'])} | {yn(t['t6'])} | {mg} |" if first else " | | | | | | | |"))
    L += ["", "7-block cluster CIs and sensitivities per contrast are in (b). Cluster verdict: both contrasts' cluster CI lower bound > 0.", ""]
    L += ["## (b) Contrast table (estimate | item 95% CI | 7-block cluster 95% CI | 6-block no-probes est [CI] | 6-domain t-interval [centre = mean of domain means])", ""]
    for s, res in o["results"].items():
        L += [f"### {cf['runs'][s]}", "", "| contrast | n | est | item 95% | item 98.75% | 7-block 95% | 6-block est, 95% | t6 centre, 95% | p boot | p flip |", "|---|---|---|---|---|---|---|---|---|---|"]
        for nm, c in res.items():
            L.append(f"| {nm} | {c['n']} | {f3(c['est'])} | {ci(c['ci95'])} | {ci(c['ci98_75'])} | {ci(c['cluster7'])} | {f3(c['est6'])}, {ci(c['cluster6'])} | {f3(c['t6']['centre'])}, {ci(c['t6']['ci'])} | {c['p_boot']:.4f} | {c['p_signflip']:.4f} |")
        L.append("")
    r = o["retest"]; P = r["primary"]
    L += ["## (c) Judge test-retest (same generation text judged in F1 and F3 runs)", "",
          "Primary set: per recipient, conds none/own/rand0/rand1/rand2, items with byte-identical text in the F1 and F3 files. Labels 0/1/2; sigma_j on 0-1 scale; half-width = 1.96*sqrt(2)*sigma_j/sqrt(87).", "",
          "| set | n pairs | non-identical excluded | missing-label excluded | exact agreement | weighted kappa | sigma_j | half-width (n=87) | max abs shift |", "|---|---|---|---|---|---|---|---|---|"]
    for rec in ("lfm", "qwen"):
        d = P[rec]
        L.append(f"| {rec} recipient | {d['n']} | {d['n_nonidentical_excluded']} | {d['n_missing_label_excluded']} | {d['agree']:.3f} | {d['kappa_w']:.3f} | {d['sigma_j']:.3f} | {d['halfwidth_n87']:.3f} | {d['max_abs_shift']:.3f} |")
    d = P["pooled"]
    L.append(f"| pooled primary | {d['n']} | {d['n_nonidentical_excluded']} | - | {d['agree']:.3f} | {d['kappa_w']:.3f} | {d['sigma_j']:.3f} | {d['halfwidth_n87']:.3f} | {d['max_abs_shift']:.3f} |")
    e = r["extended"]
    L.append(f"| extended (all byte-identical cross-file pairs) | {e['n']} | - | {e['n_missing_label_excluded']} | {e['agree']:.3f} | {e['kappa_w']:.3f} | {e['sigma_j']:.3f} | {e['halfwidth_n87']:.3f} | - |")
    L += ["", noise_sentence(o)]
    L += ["", "Mean jd under F1 vs F3 judging of the identical texts:", "", "| recipient | cond | n | F1 judging | F3 judging | shift (F3-F1) |", "|---|---|---|---|---|---|"]
    for rec in ("lfm", "qwen"):
        for c, v in P[rec]["per_cond"].items():
            L.append(f"| {rec} | {c} | {v.get('n', v.get('n_items'))} | {v['mean_jd_F1_judging']:.3f} | {v['mean_jd_F3_judging']:.3f} | {v['shift_F3_minus_F1']:+.3f} |")
    L += [""]
    L += ["## (d) Per-domain tables (cell = mean (n+/n-); n per domain: 14, probes 3)", ""]
    for s, res in o["results"].items():
        L += [f"### {cf['runs'][s]}", "", "| contrast | " + " | ".join(DOMS + ["all"]) + " |", "|---|" + "---|" * 8]
        for nm, c in res.items():
            cells = []
            for b in DOMS + ["all"]:
                p = c["per_domain"][b]
                cells.append("n/a" if p["mean"] is None else f"{p['mean']:+.3f} ({p['npos']}+/{p['nneg']}-)")
            L.append(f"| {nm} | " + " | ".join(cells) + " |")
        L.append("")
    k = o["checks"]
    L += ["## Checks", "", f"- Max abs deviation of point estimates vs raw/analysis_final.json: {k['max_abs_dev_vs_analysis_final']:.2e} over {k['n_compared']} comparisons.",
          f"- Domain-mean reconciliation (n-weighted mean of domain means == overall within 1e-9): {k['all_reconcile']} over {k['n_contrasts']} contrasts.", ""]
    return "\n".join(L)


if __name__ == "__main__":
    main()
