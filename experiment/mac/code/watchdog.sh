#!/bin/zsh
# Every 60 s: if free memory < 15%, swap used grows > 1 GiB over baseline, or pmset reports a thermal/performance
# warning, kill OUR process (pid in logs/current.pid) and write logs/WATCHDOG_TRIGGERED. Never touches other processes.
cd "$(dirname $0)/.."
base=$(sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9.]+)M.*/\1/')
echo "$(date +%T) watchdog start, swap baseline ${base}M" >> logs/watchdog.log
while true; do
  free=$(memory_pressure | awk '/free percentage/ {gsub("%","",$NF); print $NF}')
  swap=$(sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9.]+)M.*/\1/')
  therm=$(pmset -g therm); warn=0
  echo "$therm" | grep -q "No thermal warning level has been recorded" || warn=1
  echo "$therm" | grep -q "No performance warning level has been recorded" || warn=1
  pid=$(cat logs/current.pid 2>/dev/null)
  if [[ "$pid" != "$lastpid" ]]; then base=$(cat logs/current.swapbase 2>/dev/null || echo $swap); lastpid=$pid; echo "$(date +%T) new pid $pid, swap baseline ${base}M" >> logs/watchdog.log; fi
  grow=$(echo "$swap - $base > 1024" | bc)
  echo "$(date +%T) free=${free}% swap=${swap}M therm_warn=$warn pid=$pid" >> logs/watchdog.log
  if [[ "$free" -lt 15 || "$grow" == "1" || "$warn" == "1" ]]; then
    if [[ -n "$pid" ]] && ps -p $pid -o command= | grep -q "plato-key/mac\|code/"; then
      kill -TERM $pid && echo "$(date +%T) KILLED $pid (free=$free swap=$swap warn=$warn)" | tee -a logs/watchdog.log >> logs/WATCHDOG_TRIGGERED
    fi
  fi
  sleep 60
done
