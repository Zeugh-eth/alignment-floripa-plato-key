#!/bin/zsh
# Sequential job queue: one model process at a time. Waits while any of our model processes runs.
# Pops the first line of logs/queue.txt and runs it. Line "STOP" ends the queue. Hard stop at 06:30 BRT.
cd "$(dirname $0)/.."
touch logs/queue.txt
while true; do
  [[ $(date +%H%M) -ge 0630 && $(date +%H%M) -lt 1200 ]] && { echo "$(date +%T) hard stop time reached" >> logs/queue.log; exit 0; }
  if pgrep -f "code/(steer|extract)\.py|code/round" > /dev/null; then sleep 10; continue; fi
  line=$(head -n 1 logs/queue.txt)
  if [[ -z "$line" ]]; then sleep 10; continue; fi
  tail -n +2 logs/queue.txt > logs/queue.tmp && mv logs/queue.tmp logs/queue.txt
  [[ "$line" == "STOP" ]] && { echo "$(date +%T) STOP" >> logs/queue.log; exit 0; }
  echo "$(date +%T) START $line" >> logs/queue.log
  eval "$line" >> logs/queue.out 2>&1
  echo "$(date +%T) END rc=$? $line" >> logs/queue.log
done
