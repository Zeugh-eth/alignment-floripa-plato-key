#!/data/data/com.termux/files/usr/bin/bash
# Phone env setup: Termux -> proot-distro Debian -> python venv with CPU torch + transformers.
set -x
START=$(date +%s)
mkdir -p ~/plato
export DEBIAN_FRONTEND=noninteractive
yes | pkg update -y -o Dpkg::Options::=--force-confold
pkg install -y -o Dpkg::Options::=--force-confold proot-distro python
echo "TERMUX_PKGS_DONE $(( $(date +%s)-START ))s"
proot-distro install debian || true
echo "DEBIAN_INSTALLED $(( $(date +%s)-START ))s"
proot-distro login debian --bind $HOME/plato:/plato -- bash -c '
set -x
export DEBIAN_FRONTEND=noninteractive
apt-get update && apt-get install -y python3 python3-venv python3-pip ca-certificates
python3 -m venv /opt/venv
/opt/venv/bin/pip install --upgrade pip
/opt/venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
/opt/venv/bin/pip install "transformers>=4.45" safetensors accelerate numpy scipy huggingface_hub
/opt/venv/bin/python -c "import torch,transformers;print(\"TORCH\",torch.__version__,\"TF\",transformers.__version__,\"threads\",torch.get_num_threads())"
'
echo "SETUP_DONE $(( $(date +%s)-START ))s"
