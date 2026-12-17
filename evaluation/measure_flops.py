"""FLOPs 측정 — 1차 평가(Cut-off): baseline 대비 3배 초과 시 탈락.

  # baseline 기준값 산출
  python measure_flops.py --data_dir <test_public_dir> --config <yaml> --ckpt <ckpt> \
      --out baseline_flops.json
  # 참가자 모델 측정 + 판정
  python measure_flops.py ... --out participant_flops.json --compare baseline_flops.json

측정 규약(공식):
  - torch.profiler(with_flops=True) 로 scene 1건의 k=6 추론(FLOPs 합) 측정
  - 여러 scene 평균 (기본 5) — matmul/conv 계열 연산 FLOPs 집계
  - 모든 제출물을 동일 도구·동일 scene 으로 측정하므로 상호 공정
"""
import argparse
import json

import numpy as np
import torch
from torch.profiler import ProfilerActivity, profile

from generate_submission import build_dataset, build_model, infer_batch, make_batch, prepare_scene, rollout_n_for
from challenge_rules import FLOPS_CUTOFF_RATIO, K_MODES


def measure_flops(model, ds, device, scenes=5):
    """공식 규약대로 scene당 k=6 추론 FLOPs 측정 → 결과 dict.
    (generate_submission 자가측정에서 재사용) model_config.rollout_n_internal이 켜져 있으면
    그만큼 replica를 실제로 생성한 뒤 k-medoids로 줄이는 비용까지 포함해서 측정한다."""
    n_gen = rollout_n_for(model)
    per_scene = []
    idx = 0
    while len(per_scene) < scenes and idx < len(ds):
        scene, ids, d0, num_agents = prepare_scene(ds, idx)
        idx += 1
        if len(ids) == 0:
            continue
        torch.cuda.empty_cache()
        try:
            batch = make_batch(d0, n_gen, device)
            infer_batch(model, batch, num_agents, K_MODES, 0)  # warmup (그래프/캐시)
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                         with_flops=True) as prof:
                infer_batch(model, batch, num_agents, K_MODES, 0)
        except RuntimeError as e:
            if 'out of memory' not in str(e).lower():
                raise
            torch.cuda.empty_cache()
            print(f'  [skip] OOM scene {scene[:40]} (FLOPs 는 대표 scene 평균으로 충분)')
            continue
        flops = sum(e.flops for e in prof.key_averages() if e.flops)
        per_scene.append(flops)
        print(f'  scene {scene[:40]}: {flops/1e9:.2f} GFLOPs (k={K_MODES})')

    mean_flops = float(np.mean(per_scene))
    return {
        'flops_per_scene_mean': mean_flops,
        'gflops_per_scene_mean': mean_flops / 1e9,
        'n_scenes': len(per_scene),
        'k_modes': K_MODES,
        'note': 'torch.profiler with_flops, scene당 k=6 추론 전체',
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_dir', required=True)
    ap.add_argument('--config', required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--scenes', type=int, default=5)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--out', default='flops.json')
    ap.add_argument('--compare', default=None, help='baseline_flops.json (참가자 판정용)')
    args = ap.parse_args()

    model = build_model(args.config, args.ckpt, args.device)
    ds = build_dataset(args.data_dir)
    result = measure_flops(model, ds, args.device, args.scenes)
    if args.compare:
        with open(args.compare) as f:
            base = json.load(f)
        ratio = result['flops_per_scene_mean'] / base['flops_per_scene_mean']
        result['baseline_ratio'] = ratio
        result['cutoff_pass'] = bool(ratio <= FLOPS_CUTOFF_RATIO)
        print(f'baseline 대비 {ratio:.2f}x -> '
              f"{'통과' if result['cutoff_pass'] else '탈락(>3x)'}")
    with open(args.out, 'w') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
