"""[QA] 공식 지표 단위 테스트 — 손계산 가능한 합성 데이터로 evaluate_submission 검증.

  python test_metric.py     # PASS/FAIL 출력, 회귀 테스트용

시나리오 (agent 2 + ego):
  agent1: 미래 80 step 전부 valid.
          mode0 = GT + 1.0m / mode1~4 = GT + 2.0m / mode5 = GT + 0.5m
          → ADE = [1.0, 2, 2, 2, 2, 0.5] → ADE₁ = 1.0, ADE₆ = 0.5
  agent2: 미래 40 step 만 valid (부분 관측).
          valid 구간: mode0 = GT + 2.0m / mode3 = GT + 1.0m / 나머지 = GT + 3.0m
          invalid 구간 예측 = GT + 999m (마스킹 검증용 독약 — 포함되면 값 폭발)
          → ADE₁ = 2.0, ADE₆ = 1.0
기대값: minADE₁ = (1.0+2.0)/2 = 1.5   minADE₆ = (0.5+1.0)/2 = 0.75
        minFDE₁ = 1.5, minFDE₆ = 0.75 (상수 오프셋이라 동일), agents = 2
"""
import json
import os
import pickle
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def build_fixture(tmp):
    gt_dir = os.path.join(tmp, 'gt')
    os.makedirs(gt_dir)
    A, T = 3, 91                       # ego + agent 2
    pos = np.zeros((A, T, 3))
    valid = np.zeros((A, T), dtype=bool)
    # ego(0): 원점 고정, 전 구간 valid
    valid[0] = True
    # agent1(1): t=10 에 (5,0), 미래는 +x 등속 — 전 구간 valid
    valid[1] = True
    pos[1, :, 0] = 5.0 + 0.5 * (np.arange(T) - 10)
    # agent2(2): t=10 에 (8,0), 미래 t=11..50 만 valid (40 step)
    valid[2, :51] = True
    pos[2, :, 0] = 8.0 + 0.3 * (np.arange(T) - 10)

    agent = {'position': pos, 'valid_mask': valid,
             'type': np.array([0, 0, 0]), 'av_index': 0}
    with open(os.path.join(gt_dir, 'synthetic_scene_000.pkl'), 'wb') as f:
        pickle.dump({'agent': agent}, f)

    gt_fut = pos[:, 11:, :2]                                  # (A,80,2)
    traj = np.zeros((2, 6, 80, 2), dtype=np.float32)
    # agent1 (row0): y 오프셋 상수
    for m, off in enumerate([1.0, 2.0, 2.0, 2.0, 2.0, 0.5]):
        traj[0, m] = gt_fut[1] + np.array([0.0, off])
    # agent2 (row1): valid 40step 만 정상 오프셋, invalid 구간은 +999 독약
    v2 = valid[2, 11:]                                        # (80,)
    for m, off in enumerate([2.0, 3.0, 3.0, 1.0, 3.0, 3.0]):
        traj[1, m] = gt_fut[2] + np.array([0.0, off])
        traj[1, m, ~v2] = gt_fut[2][~v2] + 999.0
    arrays = {'synthetic_scene_000||ids': np.array([1, 2], dtype=np.int64),
              'synthetic_scene_000||traj': traj,
              '__scenes__': np.array(['synthetic_scene_000'])}
    sub = os.path.join(tmp, 'sub.npz')
    np.savez_compressed(sub, **arrays)
    return gt_dir, sub


def main():
    tmp = tempfile.mkdtemp(prefix='metric_test_')
    gt_dir, sub = build_fixture(tmp)
    out = os.path.join(tmp, 'res')
    r = subprocess.run([sys.executable, os.path.join(HERE, 'evaluate_submission.py'),
                        '--submission', sub, '--gt_dir', gt_dir, '--out_prefix', out],
                       capture_output=True, text=True)
    print(r.stdout)
    if r.returncode != 0:
        print(r.stderr)
        print('FAIL: evaluator 비정상 종료')
        sys.exit(1)
    with open(out + '_metrics.json') as f:
        m = json.load(f)
    expect = {'minADE_1': 1.5, 'minADE_6': 0.75,
              'minFDE_1': 1.5, 'minFDE_6': 0.75, 'n_agents': 2}
    ok = True
    for k, v in expect.items():
        got = m[k]
        good = abs(got - v) < 1e-9
        ok &= good
        print(f'  {k:10s}: 기대 {v}  실측 {got}  {"✓" if good else "✗ MISMATCH"}')
    print('\n✅ METRIC TEST PASS — 모드6×스텝80 평균·valid 마스킹·min/mode0 선택 모두 정확'
          if ok else '\n❌ METRIC TEST FAIL')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
