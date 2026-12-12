#!/data/data/com.termux/files/usr/bin/bash
# FINAL (02:58): frozen test set, setting chosen on dev BEFORE touching test:
# rule = largest dev transfer gain with neutral-NLL increase <= 0.15 nats -> qwen19_to_lfm10, alpha 0.2.
cd ~/plato
sha256sum data/test.jsonl > logs/test_sha_at_final.txt
code/run.sh s4_eval.py qwen19_to_lfm10 test --alphas 0.2 --conds none,transfer,native,random0,reversed,random1 --nll_paras 15 --round final
echo FINAL_EVAL_DONE
code/run.sh s5_gen.py qwen19_to_lfm10 0.2 --conds none,transfer,native,reversed --n 8 --round final
echo FINAL_GEN_DONE
