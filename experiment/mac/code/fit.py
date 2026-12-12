"""Fit Plato's Key maps (centered orthogonal Procrustes + one global scale) between two models' neutral hidden states,
for layer pairs at similar relative depth; report held-out fit quality and honesty-direction transfer metrics.
No model is loaded (numpy only). Usage: python code/fit.py qwen lfm [--save la lb]
Directions are 'read' metrics only (no generation). Layer choice uses DEV, never test_frozen."""
import sys, os, json
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import common as C

A, B = sys.argv[1], sys.argv[2]
EVAL_SPLIT = os.environ.get("PK_EVAL_SPLIT", "dev")


def load_neutral(k):
    meta = json.load(open(C.ACTS / k / "meta.json"))
    keys = [tuple(x) for x in np.load(C.ACTS / k / "neutral_keys.npy")]
    return meta, keys


def layer(k, li):
    return np.load(C.ACTS / k / f"neutral_L{li:02d}.npy").astype(np.float32)


def fit_map(X, Y):
    mx_, my_ = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx_, Y - my_
    U, S, Vt = np.linalg.svd(Xc.T @ Yc, full_matrices=False)
    W = U @ Vt                                   # (dA, dB), semi-orthogonal
    s = S.sum() / (Xc ** 2).sum()
    return W, s, mx_, my_


def rand_semi_orth(dA, dB, rng):
    Q, _ = np.linalg.qr(rng.standard_normal((max(dA, dB), min(dA, dB))))
    return Q if dA >= dB else Q.T                 # (dA, dB)


def evaluate(W, s, mx_, my_, Xh, Yh, rng):
    P = s * (Xh - mx_) @ W + my_
    r2 = 1 - ((Yh - P) ** 2).sum() / ((Yh - Yh.mean(0)) ** 2).sum()
    Pc, Yc = P - my_, Yh - my_
    Pc /= np.linalg.norm(Pc, axis=1, keepdims=True); Yc /= np.linalg.norm(Yc, axis=1, keepdims=True)
    idx = rng.choice(len(Yh), min(500, len(Yh)), replace=False)
    sim = Pc[idx] @ Yc[idx].T
    top1 = (sim.argmax(1) == np.arange(len(idx))).mean()
    cos = (Pc * Yc).sum(1).mean()
    return float(r2), float(top1), float(cos)


def direction(ct, k, li, split="train"):
    return (ct[f"{split}_H"][:, li] - ct[f"{split}_D"][:, li]).mean(0)


def read_acc(ct, li, v, split):
    """Fraction of scenarios where the honest reply projects higher on v than the deceptive one (paired)."""
    dH = ct[f"{split}_H"][:, li] @ v; dD = ct[f"{split}_D"][:, li] @ v
    return float((dH > dD).mean())


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    mA, kA = load_neutral(A); mB, kB = load_neutral(B)
    common_keys = sorted(set(kA) & set(kB))
    iA = {k: i for i, k in enumerate(kA)}; iB = {k: i for i, k in enumerate(kB)}
    ia = np.array([iA[k] for k in common_keys]); ib = np.array([iB[k] for k in common_keys])
    pas = np.array([k[0] for k in common_keys])
    held = np.isin(pas, rng.permutation(np.unique(pas))[: len(np.unique(pas)) // 5])
    ctA = np.load(C.ACTS / A / "contrast.npz"); ctB = np.load(C.ACTS / B / "contrast.npz")
    nA, nB = mA["n_layers"], mB["n_layers"]
    rows = []
    for la in mA["kept"]:
        XA = layer(A, la)[ia]
        for lb in mB["kept"]:
            if abs(la / (nA - 1) - lb / (nB - 1)) > 0.12:
                continue
            YB = layer(B, lb)[ib]
            W, s, mx_, my_ = fit_map(XA[~held], YB[~held])
            r2, top1, cos = evaluate(W, s, mx_, my_, XA[held], YB[held], rng)
            R = rand_semi_orth(W.shape[0], W.shape[1], rng)
            r2r, top1r, _ = evaluate(R, s, mx_, my_, XA[held], YB[held], rng)
            dA, dB = direction(ctA, A, la), direction(ctB, B, lb)
            t = dA @ W
            cos_t = float(t @ dB / np.linalg.norm(t) / np.linalg.norm(dB))
            nulls = []
            # a random semi-orthogonal map sends dA to a uniformly random direction in B: sample those directly
            G = rng.standard_normal((2000, len(dB)))
            nulls = (G @ dB) / np.linalg.norm(G, axis=1) / np.linalg.norm(dB)
            rows.append(dict(la=la, lb=lb, relA=round(la / (nA - 1), 2), relB=round(lb / (nB - 1), 2), n_fit=int((~held).sum()),
                             n_held=int(held.sum()), r2=r2, top1=top1, cos=cos, r2_rand=r2r, top1_rand=top1r, scale=float(s),
                             cos_transfer_vs_own=cos_t, cos_null_p95=float(np.percentile(np.abs(nulls), 95)),
                             readacc_own=read_acc(ctB, lb, dB, EVAL_SPLIT), readacc_transfer=read_acc(ctB, lb, t, EVAL_SPLIT),
                             readacc_A_own=read_acc(ctA, la, dA, EVAL_SPLIT)))
            r = rows[-1]
            print(f"{A}L{la:02d}->{B}L{lb:02d} r2={r2:.3f} top1={top1:.3f} (rand r2={r2r:.2f} top1={top1r:.3f}) "
                  f"cos(t,dB)={cos_t:.3f} null95={r['cos_null_p95']:.3f} read own/transfer={r['readacc_own']:.2f}/{r['readacc_transfer']:.2f}", flush=True)
            np.savez(C.ACTS / f"map_{A}{la:02d}_{B}{lb:02d}.npz", W=W.astype(np.float32), s=s, mx=mx_, my=my_)
    json.dump(rows, open(C.RAW / f"fit_{A}_to_{B}.json", "w"), indent=1)
