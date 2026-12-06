#!/bin/bash
# KG1 sweep: 2 tasks x inject{0,1} x pos{learned,nope} x tsched{prop,fixed} x 4 seeds = 64 runs
# Round-robin over GPUs 0-3, sequential within each GPU.
set -u
PY=$HOME/micromamba/envs/vllm/bin/python
cd "$(dirname "$0")"
mkdir -p runs logs

i=0
for task in parity carry; do
  for inject in 1 0; do
    for pos in learned nope; do
      for tsched in prop fixed; do
        for seed in 0 1 2 3; do
          gpu=$((i % 4))
          name="${task}_inj${inject}_${pos}_${tsched}_s${seed}"
          echo "CUDA_VISIBLE_DEVICES=$gpu $PY train.py --task $task --inject $inject --pos $pos --tsched $tsched --seed $seed --outdir runs/$name > logs/$name.log 2>&1" >> queue_gpu$gpu.sh
          i=$((i + 1))
        done
      done
    done
  done
done

for gpu in 0 1 2 3; do
  nohup bash queue_gpu$gpu.sh > logs/queue_gpu$gpu.log 2>&1 &
  echo "launched queue for GPU $gpu (pid $!)"
done
