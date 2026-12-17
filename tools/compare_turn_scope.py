"""
ego 기준 vs eval_targets 기준으로 "이 씬은 회전 씬인가"를 분류했을 때
얼마나 다른 결과가 나오는지 직접 교차비교.

씬 단위 라벨은 oversample_turns.py의 classify_scene()과 완전히 같은 로직
(eval_targets 중 하나라도 turn/uturn이면 'turn') 재사용.

Usage:
  python tools/compare_turn_scope.py --pkl_dir data/processed/val_new
"""
import argparse
import glob
import os
import sys
from collections import Counter

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from analyze_scenario_types import classify_one  # noqa: E402


def scene_label(labels):
    if any(l in ('turn_left', 'turn_right', 'uturn') for l in labels):
        return 'turn'
    if any(l == 'straight' for l in labels):
        return 'straight'
    if labels and all(l == 'stationary' for l in labels):
        return 'stationary'
    return 'other'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pkl_dir', required=True)
    ap.add_argument('--sample', type=int, default=0)
    args = ap.parse_args()

    paths = sorted(glob.glob(os.path.join(args.pkl_dir, '*.pkl')))
    if args.sample:
        paths = paths[:args.sample]
    print(f'scene {len(paths)}개')

    ego_labels = []
    tgt_labels = []
    cross = Counter()
    turn_count_dist = Counter()   # 씬당 회전 eval-target 개수
    turn_frac_bins = Counter()    # 씬당 회전 eval-target 비율 구간
    for p in paths:
        ego_l = scene_label(classify_one(p, use_future=True, agent_scope='ego'))
        tgt_raw = classify_one(p, use_future=True, agent_scope='eval_targets')
        tgt_l = scene_label(tgt_raw)
        ego_labels.append(ego_l)
        tgt_labels.append(tgt_l)
        cross[(ego_l, tgt_l)] += 1

        n_turn = sum(1 for l in tgt_raw if l in ('turn_left', 'turn_right', 'uturn'))
        n_total = len(tgt_raw)
        turn_count_dist[n_turn] += 1
        if n_total > 0:
            frac = n_turn / n_total
            if frac == 0:
                bin_ = '0%'
            elif frac < 0.25:
                bin_ = '0~25%'
            elif frac < 0.5:
                bin_ = '25~50%'
            elif frac < 0.75:
                bin_ = '50~75%'
            else:
                bin_ = '75~100%'
            turn_frac_bins[bin_] += 1

    n = len(paths)
    print('\n=== ego 기준 씬 분포 ===')
    for k, v in Counter(ego_labels).most_common():
        print(f'  {k:12s}: {v:6d} ({v/n*100:5.1f}%)')

    print('\n=== eval_targets 기준 씬 분포 (하나라도 회전이면 turn) ===')
    for k, v in Counter(tgt_labels).most_common():
        print(f'  {k:12s}: {v:6d} ({v/n*100:5.1f}%)')

    ego_turn = sum(1 for l in ego_labels if l == 'turn')
    tgt_turn = sum(1 for l in tgt_labels if l == 'turn')
    both = cross[('turn', 'turn')]
    ego_only = sum(v for (e, t), v in cross.items() if e == 'turn' and t != 'turn')
    tgt_only = sum(v for (e, t), v in cross.items() if e != 'turn' and t == 'turn')
    neither = n - both - ego_only - tgt_only

    print('\n=== 교차표 (turn 기준 씬 개수) ===')
    print(f'  둘 다 turn                     : {both:6d}')
    print(f'  ego만 turn (eval_targets는 아님) : {ego_only:6d}  <- 지금 방식이 불필요하게 오버샘플링하는 씬')
    print(f'  eval_targets만 turn (ego는 아님) : {tgt_only:6d}  <- 지금 방식이 놓치고 있는 씬')
    print(f'  둘 다 turn 아님                 : {neither:6d}')
    print(f'\nego 기준 turn 비율      : {ego_turn/n*100:.1f}%')
    print(f'eval_targets 기준 turn 비율: {tgt_turn/n*100:.1f}%')
    if ego_turn:
        overlap = both / ego_turn * 100
        print(f'ego-turn 씬 중 eval_targets로도 turn인 비율: {overlap:.1f}%  (나머지는 "잘못 오버샘플링됨")')
    if tgt_turn:
        recall = both / tgt_turn * 100
        print(f'eval_targets-turn 씬 중 ego 기준으로도 잡히는 비율: {recall:.1f}%  (나머지는 "놓친 씬")')

    print('\n=== 씬당 회전 eval-target 개수 분포 (threshold 정할 때 참고) ===')
    for k in sorted(turn_count_dist):
        v = turn_count_dist[k]
        cum_ge = sum(vv for kk, vv in turn_count_dist.items() if kk >= k)
        print(f'  회전 {k:2d}명: {v:6d}씬 ({v/n*100:5.1f}%)   [>={k}명인 씬 누적: {cum_ge/n*100:5.1f}%]')

    print('\n=== 씬당 회전 eval-target "비율" 구간 분포 ===')
    for k in ('0%', '0~25%', '25~50%', '50~75%', '75~100%'):
        v = turn_frac_bins.get(k, 0)
        print(f'  {k:8s}: {v:6d}씬 ({v/n*100:5.1f}%)')


if __name__ == '__main__':
    main()
