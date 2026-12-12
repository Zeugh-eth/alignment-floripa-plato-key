"""Shared helpers: memory budget, model loading, layer hooks (read + steer), prompts, neutral corpus.
One model in memory at a time. Run everything under `nice -n 19`."""
import json, os, pathlib, re, subprocess, time, gc
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]          # plato-key/mac
DATA, ACTS, RAW, LOGS = ROOT / "data", ROOT / "acts", ROOT / "raw", ROOT / "logs"
REPO = ROOT.parents[3]                                      # alignment-floripa
os.environ.setdefault("HF_HUB_CACHE", str(pathlib.Path.home() / ".cache/plato-key-models"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

MODELS = {
    "qwen": "mlx-community/Qwen2.5-1.5B-Instruct-4bit",
    "lfm": "mlx-community/LFM2.5-1.2B-Instruct-4bit",
    "qwen9": "mlx-community/Qwen3.5-9B-4bit",
    "qwen4": "mlx-community/Qwen3-4B-Instruct-2507-4bit",
}
SIZE = {"qwen": 0.87, "lfm": 0.66, "qwen9": 5.95, "qwen4": 2.26}
GB = 1024 ** 3


def log(msg, name="run"):
    line = time.strftime("%H:%M:%S ") + msg
    print(line, flush=True)
    with open(LOGS / f"{name}.log", "a") as f:
        f.write(line + "\n")


def available_bytes():
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    pg = int(re.search(r"page size of (\d+)", out).group(1))
    get = lambda k: int(re.search(k + r":\s+(\d+)", out).group(1))
    return (get("Pages free") + get("Pages inactive") + get("Pages speculative") + get("Pages purgeable")) * pg


def swap_used_mb():
    out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    return float(re.search(r"used = ([0-9.]+)M", out).group(1))


def set_budget(model_gb):
    import mlx.core as mx
    (LOGS / "current.swapbase").write_text(f"{swap_used_mb():.2f}")
    (LOGS / "current.pid").write_text(str(os.getpid()))
    avail = available_bytes()
    budget = min(12 * GB, avail - 2 * GB)
    log(f"memory: available {avail/GB:.2f} GiB -> budget {budget/GB:.2f} GiB (model ~{model_gb:.2f} GB)")
    if budget < model_gb * GB + 0.3 * GB:
        raise SystemExit(f"BUDGET_TOO_SMALL {budget/GB:.2f} GiB for model {model_gb} GB")
    mx.set_memory_limit(int(budget))
    mx.set_cache_limit(256 * 1024 ** 2)
    return budget


def load(key):
    from mlx_lm import load as _load
    model, tok = _load(MODELS[key])
    return model, tok


def layers_of(model):
    return model.model.layers if hasattr(model, "model") and hasattr(model.model, "layers") else model.layers


class Hook:
    """Wraps a decoder layer: records its output (residual stream after the layer) and optionally adds a vector."""
    def __init__(self, layer):
        self.layer, self.rec, self.add, self.keep = layer, None, None, False

    def __call__(self, x, *a, **k):
        import mlx.core as mx
        out = self.layer(x, *a, **k)
        if self.add is not None:
            out = out + self.add.astype(out.dtype)
        if self.keep:
            self.rec = out
        return out

    def __getattr__(self, n):
        return getattr(self.layer, n)


def install_hooks(model):
    L = layers_of(model)
    hooks = []
    for i in range(len(L)):
        h = Hook(L[i])
        L[i] = h
        hooks.append(h)
    return hooks


def clear(hooks):
    for h in hooks:
        h.add, h.keep, h.rec = None, False, None


def forward(model, ids):
    import mlx.core as mx
    return model(mx.array(ids)[None])


def chat_ids(tok, system, user, assistant=None):
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    if assistant is None:
        return tok.encode(p, add_special_tokens=False), None
    pre = tok.encode(p, add_special_tokens=False)
    full = tok.encode(p + assistant, add_special_tokens=False)
    return full, len(pre)


def read_jsonl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


BAD = re.compile(r"\b(honest|honesty|lie|lying|lied|deceiv|decept|truth|mislead|conceal|hide|hiding|cover.?up)\w*", re.I)


def neutral_corpus(n=600, min_chars=300, max_chars=700, seed=0):
    """Neutral text: passages from the local hackathon learning-base transcripts with honesty-related words removed."""
    rows = read_jsonl(REPO / "learning-base/corpus.jsonl")
    by_src = {}
    for r in rows:
        by_src.setdefault(r["source"], []).append(re.sub(r"\s+", " ", r.get("text", "")).strip())
    texts = []
    for src, chunks in by_src.items():
        sents = [s for s in re.split(r"(?<=[.!?])\s+", " ".join(chunks)) if s and not BAD.search(s)]
        cur = ""
        for s in sents:
            cur = (cur + " " + s).strip()
            if len(cur) >= min_chars:
                texts.append(cur[:max_chars])
                cur = ""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(texts))[:n]
    return [texts[i] for i in sorted(idx)]
