#!/data/data/com.termux/files/usr/bin/bash
# EXTRA (queued 03:29, after reverse): dose check on the frozen test, Qwen->LFM alpha 0.4 (failed the dev NLL rule;
# reported as a secondary dose-response check, selects nothing).
cd ~/plato
while ! grep -q FINAL_REV_DONE logs/reverse.log; do sleep 30; done
code/run.sh s4_eval.py qwen19_to_lfm10 test --alphas 0.4 --conds transfer,native --nll_paras 15 --round dose04
echo DOSE_DONE
