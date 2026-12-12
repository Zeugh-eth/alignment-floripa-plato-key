#!/data/data/com.termux/files/usr/bin/bash
# run.sh <script.py> [args] : run a python step inside proot Debian with /plato bound to ~/plato
cd ~/plato
exec proot-distro login debian --bind $HOME/plato:/plato -- env TZ='<-03>3' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 HF_HUB_DISABLE_TELEMETRY=1 bash -c "cd /plato/code && /opt/venv/bin/python -u $*"
