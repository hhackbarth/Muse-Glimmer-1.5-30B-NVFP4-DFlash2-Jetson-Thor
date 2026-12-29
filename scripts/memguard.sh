#!/usr/bin/env bash
# Memory guard: the Thor has unified memory and usually no swap, so a server that takes too much can freeze the whole machine.
# Kills ONE container when MemAvailable stays below FLOOR GiB for HOLD seconds, or is twice in a row below HARD GiB.
# Ends with the container.   memguard.sh CONTAINER FLOOR HARD HOLD LOGFILE
set -u
C=$1; FLOOR=$2; HARD=$3; HOLD=$4; LOG=$5
say(){ echo "$(date '+%F %T') $C: $*" >> "$LOG"; }
say "watching, floor $FLOOR GiB for $HOLD s, hard limit $HARD GiB"
low=0; hard=0; seen=0; t0=$SECONDS; n=0
while :; do
  if [ $((n++ % 8)) = 0 ]; then
    if [ "$(docker inspect -f '{{.State.Running}}' "$C" 2>/dev/null)" = true ]; then seen=1
    elif [ $seen = 1 ] || [ $((SECONDS - t0)) -gt 120 ]; then say "container is gone, done"; exit 0; fi
  fi
  a=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
  if [ "$a" -lt $((HARD*1024)) ]; then hard=$((hard+1)); else hard=0; fi
  if [ "$a" -lt $((FLOOR*1024)) ]; then low=$((low+1)); else low=0; fi
  if [ $hard -ge 2 ] || [ $low -ge $((HOLD*4)) ]; then say "only $a MiB left -> docker kill"; docker kill "$C" >> "$LOG" 2>&1; exit 0; fi
  sleep 0.25
done
