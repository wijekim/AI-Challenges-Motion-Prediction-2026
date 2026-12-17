"""T_infer 측정 — 단일 scene 당 k=6 추론 소요시간 (ms, RTX 4090 기준).

  python measure_inference_time.py --data_dir <test_public_dir> \
      --config <val_yaml> --ckpt <ckpt> --scenes 100 --out timing.json

측정 규약(공식):
  - 측정 구간 = 'GPU 에 올라간 배치' -> 'k=6 예측 완료' (tokenize + rollout 전부 포함)
  - 데이터 로드/배치 구성(CPU) 은 측정에서 제외
  - warmup 후 측정, 각 scene 전후 torch.cuda.synchronize()
  - 공식 T_infer = 측정 scene 들의 평균(mean_ms)
참가자가 자체 모델을 제출할 때도 동일 규약으로 측정한다
(참가자는 generate_submission.py 와 같은 인터페이스의 추론 코드를 제출).
"""
import argparse
import json
import time

import numpy as np
import torch

from generate_submission import (build_dataset, build_model, infer_batch,
                                 infer_sequential, make_batch, prepare_scene, rollout_n_for)
from challenge_rules import K_MODES


def measure_time(model, ds, device, seed=2026, scenes=100, warmup=10):
    """공식 규약대로 T_infer 측정 → 결과 dict. (generate_submission 자가측정에서 재사용)
    model_config.rollout_n_internal이 켜져 있으면 그 replica 수로 측정(=k-medoids 축소 비용 포함)."""
    n_gen = rollout_n_for(model)
    n = min(len(ds), warmup + scenes)
    times_ms = []
    measured = 0
    n_fallback = 0
    for idx in range(len(ds)):
        if measured >= n:
            break
        scene, ids, d0, num_agents = prepare_scene(ds, idx)
        if len(ids) == 0:
            continue
        torch.cuda.empty_cache()                            # scene 간 단편화 방지
        used_fallback = False
        try:
            batch = make_batch(d0, n_gen, device)            # 측정 제외(CPU 준비)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            infer_batch(model, batch, num_agents, K_MODES, seed + idx)
            torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0
        except RuntimeError as e:
            if 'out of memory' not in str(e).lower():
                raise
            # 배포 파이프라인과 동일: OOM 시 순차(fallback) 경로 — 그 시간을 측정
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            infer_sequential(model, d0, num_agents, n_gen, seed + idx, device)
            torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            used_fallback = True
        measured += 1
        if measured > warmup:
            times_ms.append(dt_ms)
            n_fallback += int(used_fallback)

    arr = np.array(times_ms)
    return {
        'T_infer_mean_ms': float(arr.mean()),
        'median_ms': float(np.median(arr)),
        'p95_ms': float(np.percentile(arr, 95)),
        'min_ms': float(arr.min()),
        'max_ms': float(arr.max()),
        'n_scenes': int(arr.size),
        'n_oom_fallback': n_fallback,
        'k_modes': K_MODES,
        'device': torch.cuda.get_device_name(torch.device(device)),
        'note': '측정 구간 = tokenize+rollout(k=6), 데이터 로드/배치구성 제외. '
                'OOM scene 은 순차 fallback 경로 시간으로 측정(배포 동작과 동일).',
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_dir', required=True)
    ap.add_argument('--config', required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--scenes', type=int, default=100)
    ap.add_argument('--warmup', type=int, default=10)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--out', default='timing.json')
    args = ap.parse_args()

    model = build_model(args.config, args.ckpt, args.device)
    ds = build_dataset(args.data_dir)
    result = measure_time(model, ds, args.device, args.seed, args.scenes, args.warmup)
    with open(args.out, 'w') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
