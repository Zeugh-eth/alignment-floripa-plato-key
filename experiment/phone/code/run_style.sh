#!/bin/zsh
# D-phone-1 runner: wait for the shared MLX lock, smoke test (2 items), then the full run, release the lock.
REPO=/Users/zeugh/Documents/ais/alignment-floripa
LOCK=$REPO/entries/D-platos-key/musts/.mlx.lock
PY=$REPO/experiments/alignment/plato-key/mac/.venv/bin/python
cd $REPO/experiments/alignment/plato-key/phone
PREFIX=${1:-style}
until mkdir $LOCK 2>/dev/null; do echo "$(date +%T) lock held by: $(cat $LOCK/owner 2>/dev/null)"; sleep 60; done
echo "D-phone-1 $$ $(date +%Y-%m-%dT%H:%M:%S)" > $LOCK/owner
trap 'rm -rf $LOCK' EXIT
echo "$(date +%T) lock acquired"
nice -n 10 $PY -u code/mlx_style_eval.py --limit 2 --nll_paras 2 --prefix smoketest_$PREFIX || exit 1
nice -n 10 $PY -u code/mlx_style_eval.py --prefix $PREFIX
echo "$(date +%T) run finished rc=$?"
