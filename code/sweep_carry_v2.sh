#!/bin/bash
# Requeue carry runs with LSB-first fixed task (v2). Round-robin GPUs 0-3.
set -u
PY=$HOME/micromamba/envs/vllm/bin/python
cd "$(dirname "$0")"
mkdir -p runs logs
rm -f cqueue_gpu*.sh

i=0
for inject in 1 0; do
  for pos in learned nope; do
    for tsched in prop fixed; do
      for seed in 0 1 2 3; do
        gpu=$((i % 4))
        name="carryv2_inj${inject}_${pos}_${tsched}_s${seed}"
        echo "CUDA_VISIBLE_DEVICES=$gpu $PY train.py --task carry --inject $inject --pos $pos --tsched $tsched --seed $seed --outdir runs/$name > logs/$name.log 2>&1" >> cqueue_gpu$gpu.sh
        i=$((i + 1))
      done
    done
  done
done

for gpu in 0 1 2 3; do
  nohup bash cqueue_gpu$gpu.sh > logs/cqueue_gpu$gpu.log 2>&1 &
  echo "launched carry-v2 queue for GPU $gpu (pid $!)"
done
