#!/data/data/com.termux/files/usr/bin/bash
# Phase 1: neutral states + reply states for both models (sequential, 4 threads).
cd ~/plato
code/run.sh s1_neutral.py lfm
code/run.sh s2_acts.py lfm train,dev
while [ ! -f models/Qwen2.5-1.5B-Instruct/READY ]; do sleep 20; done
code/run.sh s1_neutral.py qwen
code/run.sh s2_acts.py qwen train,dev
echo PHASE1_DONE
