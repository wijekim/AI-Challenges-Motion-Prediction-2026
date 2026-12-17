#!/bin/bash
# 공식 baseline 학습 런처 — 저장소 루트(이 파일 위치)에서 실행. 데이터는 data/ 규약(README §5-0).
cd "$(dirname "$0")"
export PYTHONPATH="$(pwd)"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p logs
nohup python train.py \
  --config configs/train/train_baseline_official.yaml \
  --save_ckpt_path ./checkpoints_out \
  > logs/train.log 2>&1 &
echo "PID: $!  (log: logs/train.log)"
