#!/bin/bash
# flx-cpu (anx-glx): memory of the timed container, one line every 10 s over a line, to say whether a fill mode fits
# the priced server's memory. Reads the container cgroup (anon + shmem), no docker call in the loop.
#   memsamp.sh START END
set -u
B=${FLX_CPU_DIR:-$PWD/flx-cpu}; ep() { date -u -d "$(echo "$1" | sed 's/T/ /; s/Z$//')" +%s; }
S=$(ep $1); E=$(ep $2)
while [ $(date +%s) -lt $S ]; do sleep 5; done
while [ $(date +%s) -lt $((E + 130)) ]; do
  id=$(docker ps -q --no-trunc -f name=flx-cpu-cell 2>/dev/null)
  if [ -n "$id" ]; then f=/sys/fs/cgroup/system.slice/docker-$id.scope/memory.stat
    [ -r $f ] && echo "$(date -u +%FT%TZ) $(awk '$1=="anon"{a=$2} $1=="shmem"{s=$2} END{printf "anon_GB=%.2f shmem_GB=%.2f", a/2^30, s/2^30}' $f) memavail_GB=$(awk '/MemAvailable/{printf "%.0f", $2/2^20}' /proc/meminfo)" >> $B/logs/mem.out
  fi
  [ "$(tail -1 $B/bench.status | cut -d' ' -f2)" = done ] && break
  sleep 10
done
