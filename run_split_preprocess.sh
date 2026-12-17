#!/bin/bash
# train_data 전체(85,126개)를 정렬 후 격번으로 나눠 두 개의 train half를 생성.
# split_odd  = 1,3,5,7...번째 (0-indexed 0,2,4,6...)
# split_even = 2,4,6,8...번째 (0-indexed 1,3,5,7...)
cd "$(dirname "$0")"
export PATH="/home/airlab/anaconda3/envs/smart/bin:$PATH"
export PYTHONPATH="$(pwd)"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p logs

echo "[1/2] split_odd (1,3,5,7...번째) 전처리 시작"
python preprocess/dataset_preprocess.py \
    --file_list data_splits/split_odd.txt \
    --prefix_root /mnt/d/Users/wjkim/train_data \
    --output_dir /home/airlab/SMART/data/processed/train_split_odd \
    --num_workers 16 > logs/preprocess_split_odd.log 2>&1
echo "[1/2] 완료 -> logs/preprocess_split_odd.log"

echo "[2/2] split_even (2,4,6,8...번째) 전처리 시작"
python preprocess/dataset_preprocess.py \
    --file_list data_splits/split_even.txt \
    --prefix_root /mnt/d/Users/wjkim/train_data \
    --output_dir /home/airlab/SMART/data/processed/train_split_even \
    --num_workers 16 > logs/preprocess_split_even.log 2>&1
echo "[2/2] 완료 -> logs/preprocess_split_even.log"

echo "전체 완료"
