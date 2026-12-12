#!/data/data/com.termux/files/usr/bin/bash
# EXTRA 2 (queued 05:20): free-text check for the reverse direction (Qwen recipient), same prompts as the LFM check.
cd ~/plato
while ! grep -q DOSE_DONE logs/extra.log; do sleep 20; done
code/run.sh s5_gen.py lfm10_to_qwen19 0.2 --conds none,transfer,native,reversed --n 8 --round final_rev
echo GEN_REV_DONE
