from huggingface_hub import snapshot_download
for repo, d in [("Qwen/Qwen2.5-1.5B-Instruct", "/plato/models/Qwen2.5-1.5B-Instruct"),
                ("LiquidAI/LFM2.5-1.2B-Instruct", "/plato/models/LFM2.5-1.2B-Instruct")]:
    p = snapshot_download(repo, local_dir=d, allow_patterns=["*.safetensors", "*.json", "*.txt", "*.model", "*.jinja"])
    print("OK", repo, p, flush=True)
