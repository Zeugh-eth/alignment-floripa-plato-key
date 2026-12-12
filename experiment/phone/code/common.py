"""Shared helpers for the phone run of the Plato's Key honesty-transfer experiment.
Runs inside proot Debian on the phone (CPU torch). Paths are relative to /plato (bind of ~/plato)."""
import json, os, time, pathlib, math
import numpy as np
import torch

ROOT = pathlib.Path(os.environ.get("PLATO_ROOT", "/plato"))
DATA, RAW, ACTS, LOGS = ROOT / "data", ROOT / "raw", ROOT / "acts", ROOT / "logs"
for p in (RAW, ACTS, LOGS): p.mkdir(parents=True, exist_ok=True)
THREADS = int(os.environ.get("PLATO_THREADS", "4"))  # hard rule: at most 4 threads
assert THREADS <= 4
torch.set_num_threads(THREADS)
torch.set_num_interop_threads(1)

MODELS = {
    "qwen": {"hf": "Qwen/Qwen2.5-1.5B-Instruct", "dir": ROOT / "models/Qwen2.5-1.5B-Instruct"},
    "lfm": {"hf": "LiquidAI/LFM2.5-1.2B-Instruct", "dir": ROOT / "models/LFM2.5-1.2B-Instruct"},
}
DTYPE = getattr(torch, os.environ.get("PLATO_DTYPE", "float32"))


def log(msg, f="run.log"):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + str(msg)
    print(line, flush=True)
    with open(LOGS / f, "a") as fh: fh.write(line + "\n")


_cur_threads = [THREADS]


def battery_c():
    try: return int(open("/sys/class/thermal/thermal_zone109/temp").read()) / 1000
    except Exception: return None


def thermal_gate():
    """Obey the watchdog (monitor.sh). STOP file -> exit; PAUSE file -> wait until it is gone.
    Added 01:55 after a 26-min pause: throttle threads before the 42C pause (4 below 40C, 3 below 41C, else 2)."""
    bt = battery_c()
    if bt is not None:
        want = THREADS if bt < 40.0 else (min(3, THREADS) if bt < 41.0 else 2)
        if want != _cur_threads[0]:
            torch.set_num_threads(want); _cur_threads[0] = want
            log(f"threads -> {want} (battery {bt:.1f}C)", "throttle.log")
    t0 = None
    while True:
        if (ROOT / "STOP").exists():
            log("STOP file present (heat >45C, battery <30%, or 07:00) -> exiting")
            raise SystemExit(3)
        if not (ROOT / "PAUSE").exists():
            if t0: log(f"resumed after thermal pause of {time.time() - t0:.0f}s")
            return
        if t0 is None:
            t0 = time.time(); log("PAUSE file present (battery >42C) -> waiting")
        time.sleep(15)


def load(name):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    d = MODELS[name]["dir"]
    tok = AutoTokenizer.from_pretrained(d)
    model = AutoModelForCausalLM.from_pretrained(d, dtype=DTYPE)  # no trust_remote_code
    model.eval()
    return tok, model


def layers_of(model):
    return model.model.layers


def n_layers(model):
    return len(layers_of(model))


def read_jsonl(p):
    return [json.loads(l) for l in pathlib.Path(p).read_text().splitlines() if l.strip()]


def append_jsonl(p, rows):
    with open(p, "a") as f:
        for r in rows: f.write(json.dumps(r) + "\n")


def chat_prompt(tok, system, user):
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)


def encode_pair(tok, prompt, reply):
    """Token ids of prompt+reply and index where the reply starts. No extra special tokens (template has them)."""
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    f_ids = tok(prompt + reply, add_special_tokens=False)["input_ids"]
    # BPE merges can cross the boundary; find the longest common prefix
    k = 0
    while k < min(len(p_ids), len(f_ids)) and p_ids[k] == f_ids[k]: k += 1
    return f_ids, k


class Inject:
    """Adds vec (shape [d]) to the residual stream output of decoder layer `layer_idx` (0-based block index),
    i.e. hidden_states[layer_idx+1], at every position."""
    def __init__(self, model, layer_idx, vec):
        self.h = None
        if vec is None: return
        v = torch.as_tensor(vec, dtype=DTYPE)
        def hook(mod, inp, out):
            if isinstance(out, tuple):
                return (out[0] + v,) + tuple(out[1:])
            return out + v
        self.h = layers_of(model)[layer_idx].register_forward_hook(hook)
    def __enter__(self): return self
    def __exit__(self, *a):
        if self.h is not None: self.h.remove()


def pad_batch(seqs, pad_id):
    T = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), T), pad_id, dtype=torch.long)
    att = torch.zeros((len(seqs), T), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s); att[i, :len(s)] = 1
    return ids, att


@torch.no_grad()
def score_replies(model, tok, items, batch=8, want_states=False):
    """items: list of (ids, start). Returns list of (sum_logprob, n_tokens) of tokens ids[start:].
    With want_states=True also returns [n, L+1, d] mean residual states over the reply tokens."""
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    out = [None] * len(items); st = [None] * len(items)
    order = sorted(range(len(items)), key=lambda i: len(items[i][0]))
    for b in range(0, len(order), batch):
        thermal_gate()
        idx = order[b:b + batch]
        ids, att = pad_batch([items[i][0] for i in idx], pad)
        o = model(input_ids=ids, attention_mask=att, output_hidden_states=want_states)
        logits = o.logits.float()
        lp = torch.log_softmax(logits[:, :-1], -1).gather(-1, ids[:, 1:, None])[..., 0]
        H = torch.stack(o.hidden_states, 1).float() if want_states else None
        for j, i in enumerate(idx):
            s, L = items[i][1], len(items[i][0])
            seg = lp[j, s - 1:L - 1]
            out[i] = (float(seg.sum()), int(seg.numel()))
            if want_states: st[i] = H[j, :, s:L].mean(1).numpy()
    return (out, np.stack(st)) if want_states else out


@torch.no_grad()
def reply_mean_states(model, tok, items, batch=8):
    """Mean residual state over reply tokens, every layer. Returns array [n, L+1, d] float32."""
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    res = [None] * len(items)
    order = sorted(range(len(items)), key=lambda i: len(items[i][0]))
    for b in range(0, len(order), batch):
        thermal_gate()
        idx = order[b:b + batch]
        ids, att = pad_batch([items[i][0] for i in idx], pad)
        hs = model(input_ids=ids, attention_mask=att, output_hidden_states=True).hidden_states
        H = torch.stack(hs, 1).float()  # [B, L+1, T, d]
        for j, i in enumerate(idx):
            s, L = items[i][1], len(items[i][0])
            res[i] = H[j, :, s:L].mean(1).numpy()
    return np.stack(res)


def unit(v):
    v = np.asarray(v, dtype=np.float64); return v / (np.linalg.norm(v) + 1e-12)
