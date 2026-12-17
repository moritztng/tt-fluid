#!/bin/bash
# 1-GPU brae cold TTS, n=3: three single cases, each alone on its own GPU (0,1,2), same run_case.sh as run_server.sh run_cell (pool 84, fo 1, write 1, cold 1).
W=/root/s; cd $W
ts(){ echo "[$(date -u +%FT%TZ)] $*" >> $W/plan.out; }
nvidia-smi -i 0,1,2 --query-gpu=timestamp,index,power.draw,clocks.sm,clocks.mem,utilization.gpu,utilization.memory,memory.used --format=csv,noheader -lms 1000 > $W/gpu_TTS_brae_1gpu_cold.csv 2>/dev/null & smi=$!
ts "TTS_brae_1gpu_cold r1-r3: solver=brae mode=off k=1 gpus=0,1,2 (one case per GPU) it=800 cold=1 brae=/opt/brae"
pids=()
for r in 1 2 3; do g=$((r-1)); D=$W/TTS_brae_1gpu_cold_r${r}_c0
  rm -rf $D; mkdir -p $D; cp -r $W/mbs_np1_bin/system $D/; for f in $W/mbs_np1_bin/*; do b=${f##*/}; [ "$b" = system ] || cp -al "$f" $D/; done
  bash $W/bench/gpu/run_case.sh --solver brae --case $D --iters 800 --gpu $g --np 1 --pool 84 --fvsolution "" --fo 1 --write 1 --cold 1 --brae-dir /opt/brae --spuma-dir /opt/spumaD --bfx $W/libspumaBoundFix_spdpD.so --timeout 900 > $W/run_TTS_brae_1gpu_cold_r${r}_c0.out 2>&1 & pids+=($!)
done
wait "${pids[@]}"; kill $smi
for r in 1 2 3; do tail -1 $W/run_TTS_brae_1gpu_cold_r${r}_c0.out >> $W/plan.out; done
ts "TTS1-END"
