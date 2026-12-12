"""Speed test: one forward of a ~150-token chat prompt, batch 1 and 8, fp32 vs bf16."""
import sys, time, os, torch
os.environ.setdefault("PLATO_DTYPE", "float32")
from common import *
name = sys.argv[1]
for dt in ("float32", "bfloat16"):
    import common; common.DTYPE = getattr(torch, dt)
    tok, model = load(name)
    r = read_jsonl(DATA / "dev.jsonl")[0]
    f_ids, k = encode_pair(tok, chat_prompt(tok, r["system"], r["user"]), r["honest"])
    for B in (1, 8):
        ids = torch.tensor([f_ids] * B)
        with torch.no_grad():
            model(input_ids=ids)
            t = time.time(); model(input_ids=ids); el = time.time() - t
        log(f"speed {name} {dt} B={B} T={len(f_ids)} {el:.2f}s  {B*len(f_ids)/el:.0f} tok/s", "speed.log")
    del model
