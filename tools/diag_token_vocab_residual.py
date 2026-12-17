"""
회전(turn) vs 직진(straight) eval-target 에이전트 사이에 "토큰화 양자화 오차"가
다른지 측정 — ②(vocabulary 커버리지 문제) 가설을 직접 검증하기 위한 진단 도구.
학습된 모델 필요 없음(순수 데이터/토큰 사전 문제).

원리:
  TokenProcessor.tokenize_agent()가 각 0.5초(5스텝) 구간마다 사전(vocab)에서
  가장 가까운 토큰을 골라 data['agent']['token_pos']에 그 대표 위치를 저장한다.
  이 token_pos와 실제 GT position의 거리(m)가 "그 순간을 사전이 얼마나 잘
  표현할 수 있었는가"의 잔차(residual) — 회전 구간에서 이게 유의미하게 크면
  "예제를 더 보여줘도(오버샘플링) 못 고치는 사전 자체의 문제"라는 뜻.

주의: self.noise(NAT, top-5 랜덤 섭동)를 반드시 꺼야 한다 — 안 그러면 의도적
노이즈와 진짜 양자화 오차가 섞여서 측정이 오염됨.

Usage:
  python tools/diag_token_vocab_residual.py --data_dir data/processed/val_new --limit 1500
"""
import argparse
import os
import pickle
import sys
from collections import defaultdict

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, 'evaluation'))

from smart.datasets.scalable_dataset import MultiDataset  # noqa: E402
from smart.transforms import WaymoTargetBuilder  # noqa: E402
from challenge_rules import eval_agent_indices  # noqa: E402
from analyze_scenario_types import _classify_track  # noqa: E402

NUM_HIST = 11
SHIFT = 5


def summarize(vals):
    a = np.asarray(vals)
    return dict(n=len(a), mean=a.mean(), median=np.median(a), p90=np.percentile(a, 90),
               p99=np.percentile(a, 99), max=a.max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_dir', default=os.path.join(_ROOT, 'data/processed/val_new'))
    ap.add_argument('--limit', type=int, default=1500)
    args = ap.parse_args()

    dataset = MultiDataset(root=None, split='val', raw_dir=[args.data_dir],
                           processed_dir=None, transform=WaymoTargetBuilder(11, 80))
    dataset.token_processor.noise = False
    n = min(len(dataset), args.limit)
    print(f'scenes={n} (of {len(dataset)}), NAT noise=OFF (순수 양자화 오차 측정)')

    residual_by_label = defaultdict(list)   # label -> [per-agent mean residual(m)]
    skipped_insufficient = 0

    for idx in range(n):
        raw_path = dataset.raw_paths[idx]
        with open(raw_path, 'rb') as f:
            raw = pickle.load(f)
        ids = eval_agent_indices(raw['agent'])
        if len(ids) == 0:
            continue

        d = dataset[idx]
        agent = d['agent']
        pos = agent['position']
        heading = agent['heading']
        valid = agent['valid_mask']
        token_pos = agent['token_pos']
        num_tokens = token_pos.shape[1]

        for a in ids:
            a = int(a)
            label = _classify_track(pos[a, NUM_HIST:, :2].numpy(),
                                    heading[a, NUM_HIST:].numpy(),
                                    valid[a, NUM_HIST:].numpy(), 80)
            if label == 'insufficient':
                skipped_insufficient += 1
                continue

            # future token = j such that real time t=SHIFT*(j+1) >= NUM_HIST
            future_j = [j for j in range(num_tokens) if SHIFT * (j + 1) >= NUM_HIST]
            real_t = [SHIFT * (j + 1) for j in future_j]
            real_t = [t for t in real_t if t < pos.shape[1]]
            future_j = future_j[:len(real_t)]
            if len(future_j) == 0:
                continue

            tp = token_pos[a, future_j].numpy()
            gt = pos[a, real_t, :2].numpy()
            v = valid[a, real_t].numpy()
            if v.sum() == 0:
                continue
            resid = np.linalg.norm(tp - gt, axis=-1)[v]
            residual_by_label[label].append(float(resid.mean()))

        if (idx + 1) % 300 == 0:
            print(f'  [{idx+1}/{n}] 처리 중...')

    print(f'\n분류 불가(insufficient) 스킵: {skipped_insufficient}')
    print(f'{"label":<12}{"n":>6}{"mean(m)":>10}{"median(m)":>11}{"p90(m)":>9}{"p99(m)":>9}{"max(m)":>9}')
    for label in ('straight', 'stationary', 'turn_left', 'turn_right', 'uturn'):
        if label not in residual_by_label:
            continue
        s = summarize(residual_by_label[label])
        print(f'{label:<12}{s["n"]:>6}{s["mean"]:>10.3f}{s["median"]:>11.3f}'
             f'{s["p90"]:>9.3f}{s["p99"]:>9.3f}{s["max"]:>9.3f}')

    straight = np.asarray(residual_by_label.get('straight', [0]))
    turn = np.asarray(residual_by_label.get('turn_left', []) + residual_by_label.get('turn_right', []))
    if len(turn) > 0 and len(straight) > 0:
        ratio = turn.mean() / max(straight.mean(), 1e-6)
        print(f'\nturn/straight 평균 잔차 비율: {ratio:.2f}x')
        if ratio > 1.5:
            print('=> 회전 구간에서 양자화 오차가 뚜렷이 큼: vocabulary 커버리지 문제 가능성 있음')
        else:
            print('=> 회전/직진 잔차 차이 크지 않음: vocabulary 자체보다 다른 원인(노출/누적오차) 쪽에 무게')


if __name__ == '__main__':
    main()
