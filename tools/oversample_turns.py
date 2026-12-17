"""
회전(좌/우회전) 씬을 오버샘플링한 학습 디렉토리를 만든다 — 합성 데이터를 만드는 게
아니라, 실제로 존재하는 회전 씬을 심링크로 여러 번 더 넣어서 학습 때 더 자주
뽑히게 하는 방식. flip/rotate/scale 같은 기하학적 augmentation과 달리 새로운
(가짜) 데이터를 안 만드니 동역학적/교통규칙 위반 리스크가 전혀 없다.

분류는 analyze_scenario_types.py와 완전히 동일한 로직(heading 변화량 기반) 재사용.

사용법:
  python tools/oversample_turns.py \
      --src_dir data/processed/train_unseen_half_no_livinglab \
      --out_dir data/processed/train_unseen_half_no_livinglab_turnup \
      --turn_factor 5

  # straight/stationary도 배수를 다르게 주고 싶으면
  python tools/oversample_turns.py ... --turn_factor 5 --straight_factor 1
"""
import argparse
import glob
import os
import sys
from functools import partial
from multiprocessing import Pool

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from analyze_scenario_types import classify_one  # noqa: E402


def classify_scene(path, agent_scope):
    """씬 전체를 대표하는 라벨 하나로 요약 — 대상 agent 중 하나라도 회전이면 'turn'."""
    labels = classify_one(path, use_future=True, agent_scope=agent_scope)
    if any(l in ('turn_left', 'turn_right', 'uturn') for l in labels):
        return 'turn'
    if any(l == 'straight' for l in labels):
        return 'straight'
    if labels and all(l == 'stationary' for l in labels):
        return 'stationary'
    return 'other'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src_dir', required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--agent_scope', choices=['ego', 'eval_targets'], default='ego',
                    help='ego: 이 로그(주행 세션) 자체가 회전이었는지. '
                         'eval_targets: 예측 대상 agent 중 회전하는 애가 있는지.')
    ap.add_argument('--turn_factor', type=int, default=5, help='회전 씬을 몇 배로 늘릴지')
    ap.add_argument('--straight_factor', type=int, default=1)
    ap.add_argument('--stationary_factor', type=int, default=1)
    ap.add_argument('--other_factor', type=int, default=1)
    ap.add_argument('--num_workers', type=int, default=16)
    args = ap.parse_args()

    paths = sorted(glob.glob(os.path.join(args.src_dir, '*.pkl')))
    print(f'원본: {len(paths)}개')

    func = partial(classify_scene, agent_scope=args.agent_scope)
    with Pool(args.num_workers) as pool:
        labels = pool.map(func, paths, chunksize=64)

    factor_map = {
        'turn': args.turn_factor,
        'straight': args.straight_factor,
        'stationary': args.stationary_factor,
        'other': args.other_factor,
    }
    from collections import Counter
    print('분류 결과:', Counter(labels))

    os.makedirs(args.out_dir, exist_ok=True)
    src_dir_abs = os.path.abspath(args.src_dir)
    n_links = 0
    for path, label in zip(paths, labels):
        factor = factor_map[label]
        base = os.path.basename(path)
        name, ext = os.path.splitext(base)
        src_abs = os.path.join(src_dir_abs, base)
        for k in range(factor):
            dst_name = base if k == 0 else f'{name}__dup{k}{ext}'
            dst = os.path.join(args.out_dir, dst_name)
            if os.path.islink(dst) and not os.path.exists(dst):
                os.unlink(dst)  # 깨진 링크는 교체 (exists()는 깨진 링크를 False로 봐서 재실행 시 FileExistsError)
            if not os.path.lexists(dst):
                os.symlink(src_abs, dst)
                n_links += 1

    print(f'-> {args.out_dir} 에 심링크 {n_links}개 생성 완료')
    final_count = len(glob.glob(os.path.join(args.out_dir, '*.pkl')))
    print(f'최종 학습셋 크기: {final_count}개 (원본 {len(paths)}개 대비 {final_count/len(paths):.2f}배)')


if __name__ == '__main__':
    main()
