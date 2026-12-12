#!/data/data/com.termux/files/usr/bin/bash
# SECONDARY (after FINAL): reverse direction LFM -> Qwen with the mirrored layers (LFM 10 -> Qwen 19), alpha 0.2.
# r3 = short dev sanity check (exploratory); final_rev = frozen test set. No other tuning for this direction.
cd ~/plato
while ! grep -q FINAL_GEN_DONE logs/final.log; do sleep 30; done
code/run.sh s3_fit.py lfm qwen 10 19 --nfit_para 200
code/run.sh s4_eval.py lfm10_to_qwen19 dev --alphas 0.2 --conds none,native,transfer --nll_paras 8 --round r3
echo R3_DONE
code/run.sh s4_eval.py lfm10_to_qwen19 test --alphas 0.2 --conds none,transfer,native,random0,reversed --nll_paras 15 --round final_rev
echo FINAL_REV_DONE
