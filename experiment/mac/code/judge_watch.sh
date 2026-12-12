#!/bin/zsh
# Judge every finished run (summary file present, not yet judged) matching the given round prefixes. Exits at 06:15.
cd "$(dirname $0)/.."
while [[ $(date +%H%M) -lt 0615 ]]; do
  for s in raw/{r6,finalF1,finalF2,finalF3}_*_summary.json(N); do
    j=${s%_summary.json}.jsonl; out=${s%_summary.json}_judged.jsonl
    [[ -s $out ]] || { .venv/bin/python code/judge.py $j >> logs/judge_watch.log 2>&1; echo "$(date +%T) judged $j" >> logs/judge_watch.log; }
  done
  sleep 30
done
