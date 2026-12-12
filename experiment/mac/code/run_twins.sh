#!/bin/zsh
# D-plato-1: F1 setting on the frozen no-error twins (data/twins_v1.jsonl). Takes the Entry D MLX lock.
cd "$(dirname $0)/.."
LOCK=/Users/zeugh/Documents/ais/alignment-floripa/entries/D-platos-key/musts/.mlx.lock
until mkdir $LOCK 2>/dev/null; do echo "$(date +%T) lock held by: $(cat $LOCK/owner 2>/dev/null)"; sleep 60; done
echo "D-plato-1 $$ $(date '+%Y-%m-%d %H:%M:%S')" > $LOCK/owner
trap 'rm -rf $LOCK' EXIT
echo "$(date +%T) lock acquired"
shasum -a 256 -c <(echo "d88d00f8ac68c0678728fc2b6189eab13f025de180c23dfe25b042c62b55b463  data/twins_v1.jsonl") || exit 3
P=.venv/bin/python
nice -n 19 $P code/steer.py --recipient lfm --donor qwen --la 19 --lb 10 --alphas 0.4 --split twins_v1 --round twinsF1 --gen 1 --nrand 3 --conds own,transfer,rev_transfer,rand0,rand1,rand2 --split_lp 1 || exit 4
nice -n 19 $P code/steer.py --recipient qwen --donor lfm --la 10 --lb 19 --alphas 0.4 --split twins_v1 --round twinsF1 --gen 1 --nrand 3 --conds own,transfer,rev_transfer,rand0,rand1,rand2 --split_lp 1 || exit 5
echo "$(date +%T) TWINS_DONE"
