#!/bin/zsh
# D-plato-6: likelihood-only F1 rerun storing mh/md (no generation). Acquires the Entry D MLX lock.
cd "$(dirname $0)/.."
LOCK=../../../../entries/D-platos-key/musts/.mlx.lock
until mkdir $LOCK 2>/dev/null; do echo "$(date +%T) lock busy: $(cat $LOCK/owner 2>/dev/null)"; sleep 60; done
echo "D-plato-6 $$ $(date +%FT%T)" > $LOCK/owner
trap 'rm -rf $LOCK' EXIT
for f in raw/splitF1_lfm_from_qwen_L19-10_test_frozen.jsonl raw/splitF1_qwen_from_lfm_L10-19_test_frozen.jsonl; do
  [[ -e $f ]] && { echo "refusing to overwrite $f"; exit 1; }
done
P=.venv/bin/python
C="--alphas 0.2,0.4 --split test_frozen --round splitF1 --gen 0 --nrand 3 --conds own,transfer,rev_transfer,rand0,rand1,rand2 --dir_split train --dir_kind reply --nll_n 30 --split_lp 1"
PK_FINAL=1 nice -n 10 $P code/steer.py --recipient lfm --donor qwen --la 19 --lb 10 ${=C} || exit 1
PK_FINAL=1 nice -n 10 $P code/steer.py --recipient qwen --donor lfm --la 10 --lb 19 ${=C} || exit 1
echo "$(date +%T) splitF1 done"
