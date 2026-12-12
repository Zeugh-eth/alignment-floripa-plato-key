#!/data/data/com.termux/files/usr/bin/bash
# Direct resolve-URL downloads (the HF tree API returned 429 for this IP).
set -e
get() { repo=$1; dir=$2; shift 2; mkdir -p $dir; for f in "$@"; do
  for t in 1 2 3 4 5; do curl -fsSL --retry 3 -o "$dir/$f" "https://huggingface.co/$repo/resolve/main/$f" && break; sleep $((t*10)); done
  echo "got $repo/$f $(du -h $dir/$f | cut -f1)"; done; }
M=~/plato/models
get LiquidAI/LFM2.5-1.2B-Instruct $M/LFM2.5-1.2B-Instruct config.json generation_config.json chat_template.jinja special_tokens_map.json tokenizer.json tokenizer_config.json model.safetensors
get Qwen/Qwen2.5-1.5B-Instruct $M/Qwen2.5-1.5B-Instruct config.json generation_config.json merges.txt tokenizer.json tokenizer_config.json vocab.json model.safetensors
echo DL_DONE
