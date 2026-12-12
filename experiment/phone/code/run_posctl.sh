#!/bin/zsh
REPO=/Users/zeugh/Documents/ais/alignment-floripa
LOCK=$REPO/entries/D-platos-key/musts/.mlx.lock
PY=$REPO/experiments/alignment/plato-key/mac/.venv/bin/python
cd $REPO/experiments/alignment/plato-key/phone
until mkdir $LOCK 2>/dev/null; do echo "$(date +%T) lock held by: $(cat $LOCK/owner 2>/dev/null)"; sleep 60; done
echo "D-phone-1 $$ $(date +%Y-%m-%dT%H:%M:%S)" > $LOCK/owner
trap 'rm -rf $LOCK' EXIT
echo "$(date +%T) lock acquired"
nice -n 10 $PY -u code/mlx_style_posctl.py
echo "$(date +%T) posctl finished rc=$?"
