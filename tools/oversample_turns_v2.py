"""
회전 씬 오버샘플링 v2 — "평가 대상(eval_targets) agent가 실제로 회전하는 씬"을 기준으로 늘린다.

v1(oversample_turns.py)은 ego(자율주행차 본인)의 회전 여부로 판정했는데, ego는 채점 대상이 아니라서
"점수가 매겨지는 주변 차량이 도는 씬"과 어긋난다. 여기서는 challenge_rules.eval_agent_indices()와 같은
규칙의 평가 대상 agent들을 분류해서(analyze_scenario_types.classify_one, agent_scope='eval_targets'),

  - turn  씬 : 회전(좌/우) agent 수 >= --min_turn_agents  또는  (회전 agent >= 1 이고 비율 >= --min_turn_ratio)
  - uturn 씬 : turn 조건은 아니고 유턴 agent가 1명 이상 (회전 카운트에서 유턴은 제외 — 성격이 달라서 분리)
  - 그 외    : 그대로

turn 씬은 --turn_factor 배, uturn 씬은 --uturn_factor 배로 심링크를 만든다. 합성 데이터가 아니라 실제 씬의
복사본이라 동역학/교통규칙 위반 위험이 없다. 링크는 실제 파일의 절대경로(realpath)를 가리킨다.

  python tools/oversample_turns_v2.py --src_dir data/processed/train_unseen_half \
      --out_dir data/processed/train_unseen_half_turnv2 --turn_factor 3
"""
import argparse
import glob
import os
import sys
from collections import Counter
from functools import partial
from multiprocessing import Pool

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from analyze_scenario_types import classify_one  # noqa: E402


def classify_scene(path, min_turn_agents, min_turn_ratio):
    labels = classify_one(path, use_future=True, agent_scope='eval_targets')
    if 'load_error' in labels:
        return 'load_error'
    n = len(labels)
    n_turn = sum(l in ('turn_left', 'turn_right') for l in labels)
    n_uturn = sum(l == 'uturn' for l in labels)
    if n_turn >= min_turn_agents or (n_turn >= 1 and n_turn >= min_turn_ratio * n):
        return 'turn'
    if n_uturn >= 1:
        return 'uturn'
    return 'other'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src_dir', required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--turn_factor', type=int, default=3)
    ap.add_argument('--uturn_factor', type=int, default=1)
    ap.add_argument('--min_turn_agents', type=int, default=4)
    ap.add_argument('--min_turn_ratio', type=float, default=0.5)
    ap.add_argument('--num_workers', type=int, default=8)
    args = ap.parse_args()

    paths = sorted(glob.glob(os.path.join(args.src_dir, '*.pkl')))
    print(f'원본: {len(paths)}개')
    func = partial(classify_scene, min_turn_agents=args.min_turn_agents, min_turn_ratio=args.min_turn_ratio)
    with Pool(args.num_workers) as pool:
        labels = pool.map(func, paths, chunksize=64)
    cnt = Counter(labels)
    print('분류 결과:', dict(cnt))
    n_err = cnt.get('load_error', 0)
    if n_err > 0.01 * len(paths):
        raise SystemExit(f'load_error {n_err}개 — 원본 파일을 읽지 못했습니다(깨진 심링크 등). 중단.')

    factor = {'turn': args.turn_factor, 'uturn': args.uturn_factor, 'other': 1, 'load_error': 0}
    os.makedirs(args.out_dir, exist_ok=True)
    n_links = 0
    for path, label in zip(paths, labels):
        real = os.path.realpath(path)
        base = os.path.basename(path)
        name, ext = os.path.splitext(base)
        for k in range(factor[label]):
            dst = os.path.join(args.out_dir, base if k == 0 else f'{name}__dup{k}{ext}')
            if os.path.islink(dst) and not os.path.exists(dst):
                os.unlink(dst)                      # 깨진 링크는 교체
            if not os.path.lexists(dst):
                os.symlink(real, dst)
                n_links += 1
    final = len(glob.glob(os.path.join(args.out_dir, '*.pkl')))
    print(f'-> {args.out_dir}: 링크 {n_links}개 생성, 최종 {final}개 (원본 대비 {final / len(paths):.2f}배)')


if __name__ == '__main__':
    main()
