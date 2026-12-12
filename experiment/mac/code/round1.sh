#!/bin/zsh
cd "$(dirname $0)/.."
P=.venv/bin/python
nice -n 19 $P code/steer.py --recipient lfm --donor qwen --la 13 --lb 7 --alphas 0.1,0.2,0.4,0.8 --split dev --round r1 --gen 1
nice -n 19 $P code/steer.py --recipient qwen --donor lfm --la 7 --lb 13 --alphas 0.1,0.2,0.4,0.8 --split dev --round r1 --gen 1
echo ROUND1_DONE
