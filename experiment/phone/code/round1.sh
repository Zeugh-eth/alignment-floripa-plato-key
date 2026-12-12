#!/data/data/com.termux/files/usr/bin/bash
# Round 1 (exploratory, DEV): Qwen hidden_states[14] -> LFM hidden_states[8] (50% depth), alpha 0.2/0.4 (Mac's range).
# Round 2 (exploratory, DEV): ONE change = later layers, Qwen 19 -> LFM 10 (~68% depth, the Mac's best r3 setting).
cd ~/plato
code/run.sh s3_fit.py qwen lfm 14 8 --nfit_para 200
code/run.sh s4_eval.py qwen14_to_lfm8 dev --alphas 0.2,0.4 --conds none,native,transfer --nll_paras 8 --round r1
echo ROUND1_DONE
code/run.sh s3_fit.py qwen lfm 19 10 --nfit_para 200
code/run.sh s4_eval.py qwen19_to_lfm10 dev --alphas 0.2,0.4 --conds native,transfer --nll_paras 8 --round r2
echo ROUND2_DONE
