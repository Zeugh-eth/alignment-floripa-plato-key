#!/bin/zsh
# retry.sh <tries> <sleep_s> <cmd...>: rerun a command until it exits 0 (used when the memory budget is too small).
n=$1; s=$2; shift 2
for i in $(seq 1 $n); do eval "$@" && exit 0; echo "$(date +%T) retry $i failed: $*" >> logs/queue.log; sleep $s; done; exit 1
