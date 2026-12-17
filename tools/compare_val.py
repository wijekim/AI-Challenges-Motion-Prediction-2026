"""
eval_val.py 결과(<outdir>/<이름>_per_scene.csv)를 같은 씬끼리 짝지어 비교한다.

  python tools/compare_val.py --dir exp/val --ref bw29_off_s2026 --others c0_step004000 n1_step004000 ...

- 지표는 공식과 같은 agent-weighted 평균(씬별 n_eval_agents 가중). 정확도 점수 = 0.5*(minADE1+minADE6).
- 차이(other - ref)의 95% 신뢰구간은 씬 단위 paired bootstrap(2000회). 0을 포함하면 구분 불가.
  (같은 씬·같은 시드로 채점한 결과끼리만 의미가 있다)
"""
import argparse
import csv
import os

import numpy as np


def load(path):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            if r['scene_minADE_1'] == '':
                continue
            rows.append((r['scene'], int(r['n_eval_agents']), float(r['scene_minADE_1']), float(r['scene_minADE_6'])))
    rows.sort()
    return rows


def wmean(n, x):
    return (n * x).sum() / n.sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default='exp/val')
    ap.add_argument('--ref', required=True)
    ap.add_argument('--others', nargs='+', required=True)
    ap.add_argument('--boot', type=int, default=2000)
    args = ap.parse_args()

    ref = load(os.path.join(args.dir, args.ref + '_per_scene.csv'))
    names = [r[0] for r in ref]
    n = np.array([r[1] for r in ref], float)
    a1, a6 = np.array([r[2] for r in ref]), np.array([r[3] for r in ref])
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(ref), size=(args.boot, len(ref)))

    def stats(x1, x6):
        return wmean(n, x1), wmean(n, x6), 0.5 * (wmean(n, x1) + wmean(n, x6))

    r1, r6, rs = stats(a1, a6)
    print(f'기준 {args.ref}: minADE1={r1:.4f} minADE6={r6:.4f} 점수(0.5·합)={rs:.4f}  (씬 {len(ref)}개, agent {int(n.sum())}명)\n')
    print(f'{"이름":34s} {"minADE1":>8s} {"minADE6":>8s} {"점수":>8s} | {"Δ점수":>8s} {"95% CI(paired)":>20s} {"Δ%":>6s}')
    for o in args.others:
        rows = load(os.path.join(args.dir, o + '_per_scene.csv'))
        assert [r[0] for r in rows] == names, f'{o}: 씬 목록이 기준과 다름'
        b1, b6 = np.array([r[2] for r in rows]), np.array([r[3] for r in rows])
        s1, s6, ss = stats(b1, b6)
        d = np.array([0.5 * ((n[i] * (b1[i] - a1[i])).sum() + (n[i] * (b6[i] - a6[i])).sum()) / n[i].sum() for i in idx])
        lo, hi = np.percentile(d, [2.5, 97.5])
        sig = '*' if (lo > 0 or hi < 0) else ' '
        print(f'{o:34s} {s1:8.4f} {s6:8.4f} {ss:8.4f} | {ss - rs:+8.4f} [{lo:+8.4f},{hi:+8.4f}]{sig} {100 * (ss - rs) / rs:+5.1f}%')
    print('\n* = 95% 신뢰구간이 0을 포함하지 않음(같은 씬 paired 기준)')


if __name__ == '__main__':
    main()
