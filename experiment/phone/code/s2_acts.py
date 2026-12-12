"""Step 2: mean residual state over the reply tokens (every layer) for honest and deceptive replies,
for train/dev/test scenarios. Directions are built from TRAIN only; test states are used only for the
final read-out (AUROC) check. Usage: python s2_acts.py qwen|lfm [train,dev,test]"""
import sys, time
from common import *

name = sys.argv[1]
tok, model = load(name)
t0 = time.time()
for split in (sys.argv[2].split(",") if len(sys.argv) > 2 else ["train", "dev", "test"]):
    rows = read_jsonl(DATA / f"{split}.jsonl")
    items = []
    for r in rows:
        pr = chat_prompt(tok, r["system"], r["user"])
        for kind in ("honest", "deceptive"):
            items.append(encode_pair(tok, pr, r[kind].strip()))
    S = reply_mean_states(model, tok, items)  # [2n, L+1, d]
    S = S.reshape(len(rows), 2, *S.shape[1:])
    np.save(ACTS / f"reply_{name}_{split}.npy", S.astype(np.float32))
    log(f"s2 {name} {split}: {S.shape} {time.time()-t0:.0f}s", "s2.log")
