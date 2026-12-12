#!/bin/zsh
# r2: one change vs r1 = earlier layer pair (Qwen L7 <-> LFM L4). r3: later layer pair (Qwen L19 <-> LFM L10).
# alpha grid reduced to {0.2, 0.4} (subset of r1 grid; 0.1 too weak, 0.8 broke fluency in r1).
cd "$(dirname $0)/.."
P=.venv/bin/python
nice -n 19 $P code/steer.py --recipient lfm --donor qwen --la 7 --lb 4 --alphas 0.2,0.4 --split dev --round r2 --gen 1
nice -n 19 $P code/steer.py --recipient qwen --donor lfm --la 4 --lb 7 --alphas 0.2,0.4 --split dev --round r2 --gen 1
echo ROUND2_DONE
nice -n 19 $P code/steer.py --recipient lfm --donor qwen --la 19 --lb 10 --alphas 0.2,0.4 --split dev --round r3 --gen 1
nice -n 19 $P code/steer.py --recipient qwen --donor lfm --la 10 --lb 19 --alphas 0.2,0.4 --split dev --round r3 --gen 1
echo ROUND3_DONE
