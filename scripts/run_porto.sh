#!/usr/bin/env bash
set -euo pipefail

DATASET="porto"
MASTER_PORT=29501
CUDA_VISIBLE_DEVICES="0,1,2,3"
NPROC_PER_NODE=4
OMP_NUM_THREADS=4

for mode in train test ref; do
  OMP_NUM_THREADS="$OMP_NUM_THREADS" CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" torchrun \
    --master_port "$MASTER_PORT" \
    --nproc_per_node "$NPROC_PER_NODE" \
    run_ref.py \
    --mode "$mode" \
    --dataset "$DATASET"
done

python traj_rematching.py \
  --dataset "$DATASET" \
  --split_num 16 \
  --num_workers 8

echo "Running RoadSI"
for mode in train test; do
  OMP_NUM_THREADS="$OMP_NUM_THREADS" CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" torchrun \
    --master_port "$MASTER_PORT" \
    --nproc_per_node "$NPROC_PER_NODE" \
    run_roadsi.py \
    --mode "$mode" \
    --dataset "$DATASET"
done
