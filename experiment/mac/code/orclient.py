"""Minimal OpenRouter client. Loads the key from experiments/oversight/.env; never prints it."""
import json, os, time, threading, urllib.request, urllib.error, pathlib

ROOT = pathlib.Path(__file__).resolve().parents[5]  # alignment-floripa/
ENV = ROOT / "experiments/oversight/.env"
LEDGER = pathlib.Path(os.environ.get("PK_LEDGER", pathlib.Path(__file__).resolve().parents[1] / "raw/cost_ledger.jsonl"))
CAP_USD = float(os.environ.get("PK_CAP", "2.0"))  # v0.1: 15 USD session cap; v0.2: SC_CAP=9.5 on its own ledger
_lock = threading.Lock()

def _key():
    for line in ENV.read_text().splitlines():
        if line.startswith("OPENROUTER_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("key missing")
_KEY = _key()

def spent():
    if not LEDGER.exists(): return 0.0
    return sum(json.loads(l).get("cost", 0) or 0 for l in LEDGER.read_text().splitlines() if l.strip())

def chat(model, messages, temperature=1.0, max_tokens=600, tag="", extra=None):
    if spent() > CAP_USD:
        raise RuntimeError("session spend cap reached")
    body = {"model": model, "messages": messages, "temperature": temperature,
            "max_tokens": max_tokens, "usage": {"include": True},
            "reasoning": {"enabled": False}}
    if extra:
        body.update(extra)
        body = {k: v for k, v in body.items() if v is not None}
    data = json.dumps(body).encode()
    for attempt in range(5):
        req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", data=data,
            headers={"Authorization": f"Bearer {_KEY}", "Content-Type": "application/json",
                     "X-Title": "plato-key-mac"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                out = json.load(r)
            if "choices" not in out: raise RuntimeError(str(out)[:300])
            text = out["choices"][0]["message"].get("content") or ""
            u = out.get("usage", {})
            rec = {"t": time.time(), "tag": tag, "model": model, "served_model": out.get("model"),
                   "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
                   "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                   "cost": u.get("cost"), "finish": out["choices"][0].get("finish_reason")}
            with _lock:
                with open(LEDGER, "a") as f: f.write(json.dumps(rec) + "\n")
            return text, rec
        except (urllib.error.HTTPError, urllib.error.URLError, RuntimeError, TimeoutError) as e:
            msg = e.read().decode()[:300] if isinstance(e, urllib.error.HTTPError) else str(e)[:300]
            if attempt == 4: raise RuntimeError(f"{model}: {msg}")
            time.sleep(2 * (attempt + 1))
