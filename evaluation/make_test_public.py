"""GT 미래를 제거한 public 형식 pkl 생성 — 모의채점용 (val pkl 로 자기 test 환경 재현).

  python make_test_public.py --src_dir <private_test_dir> --out_dir <public_dir>

- agent 의 시간축(91 step) 텐서에서 미래(t>=11) 를 제거:
    float 계열 -> 0, bool(valid/predict mask) -> False
- map / traffic light / scenario_id 등 나머지는 그대로 유지.
- 각 scene 의 평가 대상 agent 목록(manifest)을 함께 기록
  -> 참가자는 제출 전 자기 submission 이 manifest 를 모두 포함하는지 확인 가능.
"""
import argparse
import json
import os
import pickle

import numpy as np
import torch

from challenge_rules import NUM_HISTORICAL_STEPS, NUM_TOTAL_STEPS, eval_agent_indices, scene_key


def strip_future(agent: dict) -> dict:
    for key, val in agent.items():
        if isinstance(val, torch.Tensor) and val.dim() >= 2 and val.shape[1] == NUM_TOTAL_STEPS:
            if val.dtype == torch.bool:
                val[:, NUM_HISTORICAL_STEPS:] = False
            else:
                val[:, NUM_HISTORICAL_STEPS:] = 0
        elif isinstance(val, np.ndarray) and val.ndim >= 2 and val.shape[1] == NUM_TOTAL_STEPS:
            if val.dtype == np.bool_:
                val[:, NUM_HISTORICAL_STEPS:] = False
            else:
                val[:, NUM_HISTORICAL_STEPS:] = 0
    return agent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src_dir', required=True, help='private test pkl 디렉토리 (GT 포함, 수정되지 않음)')
    ap.add_argument('--out_dir', required=True, help='public pkl 출력 디렉토리')
    ap.add_argument('--manifest', default=None, help='manifest json 경로 (기본: <out_dir>/../test_public_manifest.json)')
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    manifest_path = args.manifest or os.path.join(os.path.dirname(os.path.abspath(args.out_dir)),
                                                  'test_public_manifest.json')

    files = sorted(f for f in os.listdir(args.src_dir) if f.endswith('.pkl'))
    manifest = {}
    n_agents_total = 0
    for i, fn in enumerate(files):
        with open(os.path.join(args.src_dir, fn), 'rb') as f:
            data = pickle.load(f)
        ids = eval_agent_indices(data['agent'])            # 관측 정보만 사용 → strip 전/후 동일
        manifest[scene_key(fn)] = [int(x) for x in ids]
        n_agents_total += len(ids)
        data['agent'] = strip_future(data['agent'])
        with open(os.path.join(args.out_dir, fn), 'wb') as f:
            pickle.dump(data, f)
        if (i + 1) % 100 == 0 or i + 1 == len(files):
            print(f'  [{i+1}/{len(files)}] processed')

    with open(manifest_path, 'w') as f:
        json.dump(manifest, f)
    print(f'done: {len(files)} scenes, eval agents total={n_agents_total} '
          f'(평균 {n_agents_total/max(1,len(files)):.1f}/scene)')
    print(f'public dir : {args.out_dir}')
    print(f'manifest   : {manifest_path}')


if __name__ == '__main__':
    main()
