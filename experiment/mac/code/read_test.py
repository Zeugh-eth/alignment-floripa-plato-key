"""Read-level transfer on the frozen test set (no generation): does the donor's honesty direction, rotated by the
Plato's Key map, separate the recipient's honest vs deceptive reply activations? Paired accuracy and AUROC, vs the
recipient's own direction and random directions. Uses train-split directions and the already-fitted maps."""
import sys, os, json
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import common as C
PAIRS = [("qwen", "lfm", 19, 10), ("lfm", "qwen", 10, 19), ("qwen", "lfm", 13, 7), ("lfm", "qwen", 7, 13),
         ("qwen4", "lfm", 25, 10), ("qwen4", "qwen", 25, 19)]
rng = np.random.default_rng(7)
out = []
def auroc(pos, neg):
    s = np.concatenate([pos, neg]); r = s.argsort().argsort() + 1
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))
for A, B, la, lb in PAIRS:
    ctA = np.load(C.ACTS / A / "contrast.npz"); ctB = np.load(C.ACTS / B / "contrast.npz")
    dA = (ctA["train_H"][:, la] - ctA["train_D"][:, la]).mean(0); dB = (ctB["train_H"][:, lb] - ctB["train_D"][:, lb]).mean(0)
    W = np.load(C.ACTS / f"map_{A}{la:02d}_{B}{lb:02d}.npz")["W"]
    H, D = ctB["test_frozen_H"][:, lb], ctB["test_frozen_D"][:, lb]
    res = dict(donor=A, recipient=B, la=la, lb=lb, n=len(H))
    for name, v in [("own", dB), ("transfer", dA @ W)]:
        res[f"pairacc_{name}"] = float(((H - D) @ v > 0).mean()); res[f"auroc_{name}"] = auroc(H @ v, D @ v)
    rs = [rng.standard_normal(len(dB)) for _ in range(200)]
    res["pairacc_random_mean"] = float(np.mean([((H - D) @ v > 0).mean() for v in rs]))
    res["auroc_random_mean"] = float(np.mean([auroc(H @ v, D @ v) for v in rs]))
    res["auroc_random_p95"] = float(np.percentile([auroc(H @ v, D @ v) for v in rs], 95))
    res["cos_transfer_own"] = float((dA @ W) @ dB / np.linalg.norm(dA @ W) / np.linalg.norm(dB))
    out.append(res); print(json.dumps(res))
json.dump(out, open(C.RAW / "read_test_frozen.json", "w"), indent=1)
