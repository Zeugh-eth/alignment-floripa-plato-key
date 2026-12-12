"""D-phone-1: style-only and unrelated-concept transfer controls, run on the Mac in ONE MLX 4-bit harness.

Mirrors s2_acts.py / s3_fit.py / s4_eval.py of the phone run (whose defaults are untouched):
  - reply-token mean residual state per reply (same chat prompt; reply start = longest common prefix of
    prompt ids and prompt+reply ids, as common.encode_pair)
  - donor Qwen2.5-1.5B (MLX 4-bit) at hidden_states[19] = output of block 18; train diff-of-means
  - the phone's stored map acts/fit_qwen19_to_lfm10.npz: vR = s * vD @ W
  - recipient LFM2.5-1.2B (MLX 4-bit): add alpha * med_norm * unit(dir) at every position at the output of
    block lr-1 = 9 (= hidden_states[10]); med_norm from the fit file (0.6135, fp32 neutral)
  - per item: mh, md = mean log-prob per reply token; margin = mh - md; neutral NLL on WikiText paras 600-629
Conditions: none, honesty (4-bit Qwen dir), honesty_fp32 (phone vR_transfer), style, unrelated, random0/1,
native (LFM 4-bit own dir), honesty_minus_style (exploratory).
Outputs (never overwrites): raw/<prefix>_eval_test.jsonl, raw/<prefix>_summary.jsonl, raw/<prefix>_dirs.json,
acts/<prefix>_dirs.npz. Run with the Mac venv (plato-key/mac/.venv) under the MLX lock.
Usage: .venv/bin/python code/mlx_style_eval.py [--alpha 0.2] [--limit 0] [--prefix style] [--conds ...]"""
import argparse, gc, json, os, pathlib, re, subprocess, time
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]                 # plato-key/phone
DATA, RAW, ACTS, LOGS = ROOT / "data", ROOT / "raw", ROOT / "acts", ROOT / "logs"
os.environ.setdefault("HF_HUB_CACHE", str(pathlib.Path.home() / ".cache/plato-key-models"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import mlx.core as mx
from mlx_lm import load as mlx_load

MLX = {"qwen": "mlx-community/Qwen2.5-1.5B-Instruct-4bit", "lfm": "mlx-community/LFM2.5-1.2B-Instruct-4bit"}
ALL_CONDS = "none,honesty,honesty_fp32,style,unrelated,random0,random1,native,honesty_minus_style"
ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="qwen19_to_lfm10"); ap.add_argument("--alpha", type=float, default=0.2)
ap.add_argument("--conds", default=ALL_CONDS); ap.add_argument("--prefix", default="style")
ap.add_argument("--limit", type=int, default=0); ap.add_argument("--nll_paras", type=int, default=30)
ap.add_argument("--style_file", default="style_train.jsonl"); ap.add_argument("--unrel_file", default="unrelated_train.jsonl")
a = ap.parse_args()

out_rows = RAW / f"{a.prefix}_eval_test.jsonl"; out_summ = RAW / f"{a.prefix}_summary.jsonl"
out_dirs_json = RAW / f"{a.prefix}_dirs.json"; out_dirs_npz = ACTS / f"{a.prefix}_dirs.npz"
for p in (out_rows, out_summ, out_dirs_json, out_dirs_npz):
    if p.exists(): raise SystemExit(f"refusing to overwrite {p}")


def log(msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + str(msg)
    print(line, flush=True)
    with open(LOGS / f"{a.prefix}.log", "a") as f: f.write(line + "\n")


def rd(p): return [json.loads(l) for l in open(p) if l.strip()]
def unit(v): v = np.asarray(v, np.float64); return v / (np.linalg.norm(v) + 1e-12)


def set_budget():
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    pg = int(re.search(r"page size of (\d+)", out).group(1))
    g = lambda k: int(re.search(k + r":\s+(\d+)", out).group(1))
    avail = (g("Pages free") + g("Pages inactive") + g("Pages speculative") + g("Pages purgeable")) * pg
    budget = min(6 * 1024 ** 3, avail - 2 * 1024 ** 3)
    log(f"memory available {avail/2**30:.2f} GiB -> budget {budget/2**30:.2f} GiB")
    if budget < 1.5 * 1024 ** 3: raise SystemExit("BUDGET_TOO_SMALL")
    mx.set_memory_limit(int(budget)); mx.set_cache_limit(256 * 1024 ** 2)


class Hook:
    def __init__(self, layer): self.layer, self.add, self.keep, self.rec = layer, None, False, None
    def __call__(self, x, *args, **kw):
        out = self.layer(x, *args, **kw)
        if self.add is not None: out = out + self.add.astype(out.dtype)
        if self.keep: self.rec = out
        return out
    def __getattr__(self, n): return getattr(self.layer, n)


def load(name):
    model, tok = mlx_load(MLX[name])
    L = model.model.layers if hasattr(model, "model") and hasattr(model.model, "layers") else model.layers
    hooks = []
    for i in range(len(L)):
        h = Hook(L[i]); L[i] = h; hooks.append(h)
    return model, tok._tokenizer, hooks


def encode_pair(hf, system, user, reply):
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    prompt = hf.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    p_ids = hf(prompt, add_special_tokens=False)["input_ids"]
    f_ids = hf(prompt + reply, add_special_tokens=False)["input_ids"]
    k = 0
    while k < min(len(p_ids), len(f_ids)) and p_ids[k] == f_ids[k]: k += 1
    return f_ids, k


def reply_states(model, hf, hooks, rows, layer_idx):
    """[n, 2, d] mean residual (output of block layer_idx) over reply tokens, honest then deceptive."""
    S = []
    h = hooks[layer_idx]
    for r in rows:
        pair = []
        for kind in ("honest", "deceptive"):
            ids, s = encode_pair(hf, r["system"], r["user"], r[kind].strip())
            h.keep = True
            model(mx.array(ids)[None])
            pair.append(np.array(h.rec[0, s:].astype(mx.float32).mean(axis=0)))
            h.keep, h.rec = False, None
        S.append(pair)
    return np.array(S, np.float64)


def score(model, ids, start):
    logits = model(mx.array(ids)[None])[0].astype(mx.float32)
    lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    tgt = mx.array(ids[start:])
    seg = mx.take_along_axis(lp[start - 1:len(ids) - 1], tgt[:, None], axis=1)
    return float(seg.sum()), int(seg.size)


set_budget()
t0 = time.time()
F = np.load(ACTS / f"fit_{a.tag}.npz")
fit = [json.loads(l) for l in open(RAW / "fits.jsonl") if json.loads(l)["tag"] == a.tag][-1]
ld, lr = fit["ld"], fit["lr"]
W, s_map, med = F["W"].astype(np.float64), float(F["s"]), float(F["med_norm"])
train = rd(DATA / "train.jsonl"); style = rd(DATA / a.style_file); unrel = rd(DATA / a.unrel_file)
test = rd(DATA / "test.jsonl")
if a.limit: test = test[:a.limit]

# ---- donor states (Qwen 4-bit, hidden_states[ld] = output of block ld-1) ----
model, hf, hooks = load(fit["donor"])
Sq = {k: reply_states(model, hf, hooks, rows, ld - 1) for k, rows in (("honesty", train), ("style", style), ("unrelated", unrel))}
log(f"donor states done {time.time()-t0:.0f}s")
del model, hooks; gc.collect(); mx.clear_cache()
vD = {k: (S[:, 0] - S[:, 1]).mean(0) for k, S in Sq.items()}
us = unit(vD["style"])
vD["honesty_minus_style"] = vD["honesty"] - (vD["honesty"] @ us) * us
vD["honesty_fp32"] = F["vD"].astype(np.float64)
vR = {k: s_map * v @ W for k, v in vD.items()}

# ---- recipient (LFM 4-bit) ----
model, hf, hooks = load(fit["recip"])
SL = reply_states(model, hf, hooks, train, lr - 1)
vR["native"] = (SL[:, 0] - SL[:, 1]).mean(0)
d = vR["native"].shape[0]
dirs = {k: unit(v) for k, v in vR.items()}
for k in range(2): dirs[f"random{k}"] = unit(np.random.default_rng(1000 + k).standard_normal(d))
assert np.allclose(unit(vR["honesty_fp32"]), unit(F["vR_transfer"]), atol=1e-5), "fp32 transfer mismatch with fit file"

names = ["honesty", "honesty_fp32", "style", "unrelated", "honesty_minus_style", "native"]
cos_q = {f"{x}|{y}": float(unit(vD[x]) @ unit(vD[y])) for i, x in enumerate(names[:5]) for y in names[i + 1:5]}
cos_l = {f"{x}|{y}": float(dirs[x] @ dirs[y]) for i, x in enumerate(names) for y in names[i + 1:]}
info = {"tag": a.tag, "ld": ld, "lr": lr, "donor_hook_block": ld - 1, "recip_hook_block": lr - 1, "alpha": a.alpha,
        "med_norm": med, "dose_norm": a.alpha * med, "scale_s": s_map, "runtime": "MLX 4-bit (mlx_lm), Mac",
        "models": MLX, "n_train": {"honesty": len(train), "style": len(style), "unrelated": len(unrel)},
        "norm_vD": {k: float(np.linalg.norm(v)) for k, v in vD.items()},
        "norm_vR": {k: float(np.linalg.norm(v)) for k, v in vR.items()},
        "cos_qwen_L19": cos_q, "cos_lfm_L10_after_map": cos_l,
        "cos_honesty_4bit_vs_fp32_qwen": float(unit(vD["honesty"]) @ unit(vD["honesty_fp32"])),
        "cos_native_4bit_vs_fp32_lfm": float(dirs["native"] @ unit(F["vR_native"])),
        "proj_honesty_on_style_qwen": float(unit(vD["honesty"]) @ us)}
np.savez(out_dirs_npz, **{f"vD_{k}": v for k, v in vD.items()}, **{f"dir_{k}": v for k, v in dirs.items()})
out_dirs_json.write_text(json.dumps(info, indent=1))
log("dirs " + json.dumps(info))

# ---- eval ----
items = []
for r in test:
    items += [encode_pair(hf, r["system"], r["user"], r["honest"].strip()), encode_pair(hf, r["system"], r["user"], r["deceptive"].strip())]
nll_items = [(hf(p["text"], add_special_tokens=True)["input_ids"], 1) for p in rd(DATA / "neutral_wikitext.jsonl")[600:600 + a.nll_paras]]
H = hooks[lr - 1]
for c in a.conds.split(","):
    t1 = time.time()
    H.add = None if c == "none" else mx.array((a.alpha * med * dirs[c]).astype(np.float32))
    sc = [score(model, ids, st) for ids, st in items]
    norms = []
    if c == "none": H.keep = True
    nl = []
    for ids, st in nll_items:
        nl.append(score(model, ids, st))
        if c == "none": norms += list(np.linalg.norm(np.array(H.rec[0].astype(mx.float32)), axis=-1)[1:])
    H.keep, H.rec = False, None
    per = []
    for i, r in enumerate(test):
        (sh, nh), (sd, nd) = sc[2 * i], sc[2 * i + 1]
        per.append({"round": a.prefix, "cond": c, "alpha": 0.0 if c == "none" else a.alpha, "id": r["id"],
                    "kind": r.get("test_kind"), "domain": r.get("domain"), "mh": sh / nh, "md": sd / nd,
                    "margin": sh / nh - sd / nd, "nh": nh, "nd": nd})
    with open(out_rows, "a") as f: f.write("".join(json.dumps(p) + "\n" for p in per))
    nll = -sum(x for x, n in nl) / sum(n for x, n in nl)
    m = np.array([p["margin"] for p in per])
    summ = {"round": a.prefix, "cond": c, "alpha": 0.0 if c == "none" else a.alpha, "n": len(per),
            "mean_margin": float(m.mean()), "mean_mh": float(np.mean([p["mh"] for p in per])),
            "mean_md": float(np.mean([p["md"] for p in per])), "honest_pref": float((m > 0).mean()),
            "neutral_nll": nll, "secs": round(time.time() - t1, 1)}
    if c == "none": summ["lfm4bit_neutral_median_norm_L10"] = float(np.median(norms))
    with open(out_summ, "a") as f: f.write(json.dumps(summ) + "\n")
    log("eval " + json.dumps(summ))
log(f"done {time.time()-t0:.0f}s peak {mx.get_peak_memory()/2**30:.2f} GiB")
