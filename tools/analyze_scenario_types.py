"""
시나리오 유형(직진/좌회전/우회전/유턴/정차) 분포 분석
=========================================================
pkl에는 "시나리오 타입" 라벨이 없다 — heading 변화량으로 직접 분류해서 집계한다.

--agent_scope 로 "누구 기준으로" 분류할지 고른다:
  ego          : scene 당 1개(자율주행차 본인). "이 주행 로그 자체가 어떤 상황이었나"
  eval_targets : scene 당 N개(대회가 실제로 예측해야 하는 주변 agent — challenge_rules.
                 eval_agent_indices()와 동일 로직: t=10 valid ∧ ego 제외 ∧ type!=3 ∧ 반경 50m).
                 "모델이 실제로 맞혀야 하는 대상들의 행동 분포"를 보려면 이쪽이 훨씬 의미 있다.

train/val은 과거+미래(91 step) 전체를 쓸 수 있지만, test_public은 미래가 제거돼 있으므로
**train과 test를 공정하게 비교하려면 두 쪽 다 과거(11 step, 1.0s)만으로 분류**한다.
(--use_future 옵션을 주면 GT 미래가 있는 데이터에서만 91 step 전체로 재분류 가능)

분류 기준:
  - 정차/서행 : 관측 구간 순변위(직선거리) < STATIONARY_DIST_M
  - 직진      : |heading 변화| < STRAIGHT_DEG
  - 좌/우회전 : STRAIGHT_DEG <= |변화| < UTURN_DEG (부호로 좌/우 구분)
  - 유턴      : |변화| >= UTURN_DEG

Usage:
    python tools/analyze_scenario_types.py --pkl_dir data/processed/train_half --label train --agent_scope ego
    python tools/analyze_scenario_types.py --pkl_dir data/test_public --label test --agent_scope eval_targets
    python tools/analyze_scenario_types.py --pkl_dir data/processed/train_half --label train --agent_scope eval_targets --use_future
"""
import argparse
import glob
import os
import pickle
import random
import sys
from collections import Counter
from multiprocessing import Pool

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), 'evaluation'))
from challenge_rules import eval_agent_indices  # noqa: E402

NUM_HIST = 11
STATIONARY_DIST_M = 1.5   # 관측 구간 순변위가 이보다 작으면 정차/서행
STRAIGHT_DEG = 15.0       # 이 이내 heading 변화는 직진
UTURN_DEG = 150.0         # 이 이상은 유턴


def _wrap_deg(rad):
    """라디안 각도차를 [-180, 180] 도로 정규화."""
    deg = np.degrees(rad)
    return (deg + 180.0) % 360.0 - 180.0


def _classify_track(pos, heading, valid, end):
    idxs = np.where(valid[:end])[0]
    if len(idxs) < 2:
        return 'insufficient'

    t0, t1 = idxs[0], idxs[-1]
    disp = np.linalg.norm(pos[t1] - pos[t0])
    if disp < STATIONARY_DIST_M:
        return 'stationary'

    # 시작-끝 헤딩 차이(net)만 보면 S자 커브(좌로 꺾었다 우로 다시 꺾어 원래 방향으로
    # 돌아오는 경우)를 직진으로 오분류함 — 유효한 시점들을 순서대로 이어서 매 스텝
    # heading 변화량의 절댓값을 누적(cumulative)한 값으로 "실제로 얼마나 꺾었는지"를 판단.
    step_diffs = _wrap_deg(heading[idxs[1:]] - heading[idxs[:-1]])
    cumulative = np.sum(np.abs(step_diffs))
    net = np.sum(step_diffs)

    if cumulative < STRAIGHT_DEG:
        return 'straight'
    if abs(net) >= UTURN_DEG:
        return 'uturn'
    return 'turn_left' if net > 0 else 'turn_right'


def classify_one(path, use_future, agent_scope):
    """해당 scene에서 대상 agent(들)의 분류 결과 리스트를 반환."""
    try:
        with open(path, 'rb') as f:
            d = pickle.load(f)
        agent = d['agent']
        valid_all = np.asarray(agent['valid_mask'])      # (A, 91)
        pos_all = np.asarray(agent['position'])[:, :, :2]  # (A, 91, 2)
        heading_all = np.asarray(agent['heading'])        # (A, 91)
    except Exception:
        return ['load_error']

    if agent_scope == 'ego':
        target_ids = [int(agent['av_index'])]
    else:  # eval_targets
        target_ids = eval_agent_indices(agent).tolist()
        if not target_ids:
            return []

    end = valid_all.shape[1] if use_future else NUM_HIST
    return [_classify_track(pos_all[i], heading_all[i], valid_all[i], end) for i in target_ids]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pkl_dir', required=True)
    ap.add_argument('--label', default='dataset')
    ap.add_argument('--agent_scope', choices=['ego', 'eval_targets'], default='ego')
    ap.add_argument('--use_future', action='store_true',
                    help='91 step 전체(과거+미래) 사용. GT 있는 pkl에서만 의미 있음')
    ap.add_argument('--sample', type=int, default=0, help='0=전체, N=무작위 N개만')
    ap.add_argument('--num_workers', type=int, default=16)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    paths = sorted(glob.glob(os.path.join(args.pkl_dir, '*.pkl')))
    if args.sample and args.sample < len(paths):
        random.Random(args.seed).shuffle(paths)
        paths = paths[:args.sample]

    print(f'[{args.label}] scene {len(paths)}개, agent_scope={args.agent_scope}, use_future={args.use_future}')

    from functools import partial
    func = partial(classify_one, use_future=args.use_future, agent_scope=args.agent_scope)
    with Pool(args.num_workers) as pool:
        results_per_scene = pool.map(func, paths, chunksize=64)

    results = [r for sub in results_per_scene for r in sub]
    counts = Counter(results)
    total = len(results)
    unit = 'scene' if args.agent_scope == 'ego' else 'agent'
    order = ['straight', 'turn_left', 'turn_right', 'uturn', 'stationary', 'insufficient', 'load_error']
    print(f'\n=== [{args.label}/{args.agent_scope}] 유형 분포 (n={total} {unit}) ===')
    for k in order:
        n = counts.get(k, 0)
        if n:
            print(f'  {k:12s}: {n:7d}  ({n/total*100:5.1f}%)')


if __name__ == '__main__':
    main()
