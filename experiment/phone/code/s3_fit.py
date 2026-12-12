"""Step 3: fit the Plato's Key map (orthogonal Procrustes + one global scale) from donor to recipient
residual states on neutral text, validate it on held-out paragraphs, and build directions.

Map (centered): y - mu_y ~= s * (x - mu_x) @ W, with W (d_donor x d_recip) having orthonormal columns/rows
(W = U V^T from the SVD of Xc^T Yc) and s = trace(Sigma) / ||Xc||_F^2.
A difference-of-means direction is a difference of states, so it maps as v_R = s * v_D @ W.

Usage: python s3_fit.py <donor> <recip> <donor_layer> <recip_layer> [--tag T]
Writes acts/fit_<tag>.npz and appends a row to raw/fits.jsonl."""
import sys, json, argparse, time
import numpy as np
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("donor"); ap.add_argument("recip"); ap.add_argument("ld", type=int); ap.add_argument("lr", type=int)
ap.add_argument("--tag", default=None)
ap.add_argument("--nfit_para", type=int, default=300)
ap.add_argument("--center", type=int, default=1)
a = ap.parse_args()
tag = a.tag or f"{a.donor}{a.ld}_to_{a.recip}{a.lr}"
t0 = time.time()


def aligned(name, layer):
    X = np.load(ACTS / f"neutral_{name}.npy", mmap_mode="r")
    idx = np.load(ACTS / f"neutral_{name}_wordidx.npy")
    return np.asarray(X[layer], dtype=np.float32), {tuple(k): i for i, k in enumerate(idx.tolist())}


XD, kd = aligned(a.donor, a.ld)
XR, kr = aligned(a.recip, a.lr)
common_keys = sorted(set(kd) & set(kr))
fit_k = [k for k in common_keys if k[0] < a.nfit_para]
val_k = [k for k in common_keys if 500 <= k[0] < 600]
Xf = XD[[kd[k] for k in fit_k]].astype(np.float64); Yf = XR[[kr[k] for k in fit_k]].astype(np.float64)
Xv = XD[[kd[k] for k in val_k]].astype(np.float64); Yv = XR[[kr[k] for k in val_k]].astype(np.float64)

# drop rows with extreme norms (massive-activation tokens) using fit-set quantiles
def keep_mask(X, Y, qx, qy): return (np.linalg.norm(X, axis=1) < qx) & (np.linalg.norm(Y, axis=1) < qy)
qx = np.quantile(np.linalg.norm(Xf, axis=1), 0.99); qy = np.quantile(np.linalg.norm(Yf, axis=1), 0.99)
m = keep_mask(Xf, Yf, qx, qy); Xf, Yf = Xf[m], Yf[m]
mv = keep_mask(Xv, Yv, qx, qy); Xv, Yv = Xv[mv], Yv[mv]

mux = Xf.mean(0) if a.center else np.zeros(Xf.shape[1]); muy = Yf.mean(0) if a.center else np.zeros(Yf.shape[1])
Xc, Yc = Xf - mux, Yf - muy
U, S, Vt = np.linalg.svd(Xc.T @ Yc, full_matrices=False)
W = U @ Vt                                # d_donor x d_recip
s = S.sum() / (Xc ** 2).sum()


def r2(P, Y):
    return 1 - ((Y - P) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum()


Pv = s * (Xv - mux) @ W + muy
Pf = s * Xc @ W + muy
# retrieval: for 1000 held-out words, is the mapped donor state closest (cosine, centered) to the right recipient word?
rng = np.random.default_rng(0)
sel = rng.choice(len(Xv), size=min(1000, len(Xv)), replace=False)
A = (Pv[sel] - muy); B = (Yv[sel] - muy)
A /= np.linalg.norm(A, axis=1, keepdims=True); B /= np.linalg.norm(B, axis=1, keepdims=True)
top1 = float((np.argmax(A @ B.T, 1) == np.arange(len(sel))).mean())
# baseline: a random orthogonal map with the same scale (does the fitted rotation matter?)
Q, _ = np.linalg.qr(rng.standard_normal((Xf.shape[1], Xf.shape[1])))
Wr = Q[:, :Yf.shape[1]] if Xf.shape[1] >= Yf.shape[1] else np.linalg.qr(rng.standard_normal((Yf.shape[1], Xf.shape[1])))[0].T
r2_rand = r2(s * (Xv - mux) @ Wr + muy, Yv)

# directions (diff of means, TRAIN split only)
RD = np.load(ACTS / f"reply_{a.donor}_train.npy"); RR = np.load(ACTS / f"reply_{a.recip}_train.npy")
vD = (RD[:, 0, a.ld] - RD[:, 1, a.ld]).mean(0)
vR_native = (RR[:, 0, a.lr] - RR[:, 1, a.lr]).mean(0)
vR_transfer = s * vD @ W
cos = float(unit(vR_transfer) @ unit(vR_native))
cos_rand_map = float(unit(s * vD @ Wr) @ unit(vR_native))
# recipient residual scale at this layer (median token norm on neutral fit set)
med_norm = float(np.median(np.linalg.norm(Yf, axis=1)))

row = {"tag": tag, "donor": a.donor, "recip": a.recip, "ld": a.ld, "lr": a.lr, "center": a.center,
       "n_fit": int(len(Xf)), "n_val": int(len(Xv)), "scale_s": float(s),
       "r2_fit": float(r2(Pf, Yf)), "r2_val": float(r2(Pv, Yv)), "r2_val_random_rotation": float(r2_rand),
       "retrieval_top1_val": top1, "retrieval_chance": 1 / len(sel),
       "cos_transfer_vs_native": cos, "cos_randommap_vs_native": cos_rand_map,
       "norm_vD": float(np.linalg.norm(vD)), "norm_vR_native": float(np.linalg.norm(vR_native)),
       "norm_vR_transfer": float(np.linalg.norm(vR_transfer)), "recip_median_norm": med_norm,
       "secs": round(time.time() - t0, 1)}
np.savez(ACTS / f"fit_{tag}.npz", W=W.astype(np.float32), s=s, mux=mux, muy=muy, vD=vD, vR_native=vR_native,
         vR_transfer=vR_transfer, med_norm=med_norm)
append_jsonl(RAW / "fits.jsonl", [row])
log("s3 " + json.dumps(row), "s3.log")
