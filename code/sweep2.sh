#!/bin/bash
# Stage-2 sweep across all 8 GPUs.
# Arms: S5/S4/Z60 x scale{s,m,l} x 4 seeds (log-T, curriculum, inject)  = 36
#       S5 no-inject x scale s x 4 seeds                                =  4
#       streaming positive controls: parity + s5, scale s/m, 4 seeds    = 16
set -u
PY=$HOME/micromamba/envs/vllm/bin/python
cd "$(dirname "$0")"
mkdir -p runs2 logs2
rm -f q2_gpu*.sh

add() { # add <gpu-rr-index> <name> <extra args...>
  local i=$1 name=$2; shift 2
  echo "CUDA_VISIBLE_DEVICES=$((i % 8)) $PY train2.py --outdir runs2/$name $* > logs2/$name.log 2>&1" >> q2_gpu$((i % 8)).sh
}

i=0
for task in s5 s4 z60; do
  for scale in s m l; do
    for seed in 0 1 2 3; do
      add $i "${task}_${scale}_log_inj1_s${seed}" --task $task --scale $scale --tsched log --seed $seed
      i=$((i+1))
    done
  done
done
for seed in 0 1 2 3; do
  add $i "s5_s_log_inj0_s${seed}" --task s5 --scale s --tsched log --inject 0 --seed $seed
  i=$((i+1))
done
for task in parity s5; do
  for scale in s m; do
    for seed in 0 1 2 3; do
      add $i "${task}_${scale}_stream_s${seed}" --task $task --scale $scale --stream 1 --stages 8:6000,16:8000,24:10000 --seed $seed
      i=$((i+1))
    done
  done
done

for gpu in 0 1 2 3 4 5 6 7; do
  [ -f q2_gpu$gpu.sh ] && nohup bash q2_gpu$gpu.sh > logs2/q2_gpu$gpu.log 2>&1 && echo done_gpu$gpu >> logs2/q2_done.log &
  echo "launched queue GPU $gpu"
done
