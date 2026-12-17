"""
gen_rollouts.py 로 저장한 롤아웃에서 "mode 0 / 6모드를 어떻게 고르느냐"만 바꾼 추론 방식들을 오프라인으로 채점한다.
채점 공식은 evaluate_submission.py 와 같다(agent-weighted, ADE = GT 유효 step 평균 L2, minADE1 = mode 0, minADE6 = 6모드 최소).

  python tools/eval_variants.py --g exp/roll/G_b100_s2026.npz --m exp/roll/M_b100_s2026.npz

방식(이름):
  V0            기본: 롤아웃 0(greedy) = mode 0, 롤아웃 1~5(샘플) = 나머지 (현재 제출 방식)
  V1_mbr        1번: mode 0 을 스텝별 MBR 디코딩으로 만든 롤아웃으로 교체 (M 파일)
  V2_med6       2번: 기본 6개 중 나머지와 평균 거리가 가장 작은 궤적(medoid)을 mode 0 으로 (집합 동일, 순서만 변경)
  V1V2_med6     1+2: MBR 롤아웃을 포함한 6개에서 medoid 를 mode 0 으로
  V3a_medN      3번: N개 롤아웃 전체의 medoid = mode 0, 모드 1~5 = 기본 샘플 1~5
  V3b_kmedN     3번: N개 전체의 medoid = mode 0, 모드 1~5 = N개를 k-medoids(k=5)로 묶은 대표
  V3c_meanN     (참고, 합성 궤적이라 규칙 확인 필요) N개의 좌표 평균 = mode 0, 모드 1~5 = 기본 샘플
  C_*           1+3: MBR 롤아웃을 롤아웃 0 자리에 넣은 N개 집합에서 V3a/V3b
"""
import argparse
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, os.path.join(_ROOT, 'evaluation'))
from challenge_rules import eval_agent_indices, gt_future, scene_key  # noqa: E402
import pickle  # noqa: E402


def pair_dist(R):
    """R (n,N,T,2) -> (n,N,N) 궤적 간 평균 L2 거리."""
    n, N = R.shape[:2]
    D = np.zeros((n, N, N), dtype=np.float32)
    for i in range(N):
        D[:, i] = np.linalg.norm(R[:, i:i + 1] - R, axis=-1).mean(-1)
    return D


def medoid_idx(R):
    return pair_dist(R).sum(-1).argmin(-1)                                  # (n,)


def kmedoids_centers(R, k=5, iters=10):
    """agent별 k-medoids(결정적 초기화: medoid에서 시작해 가장 먼 궤적을 차례로 추가). 반환 (n,k,T,2), 클러스터 큰 순."""
    D = pair_dist(R)
    n, N = D.shape[:2]
    out = np.zeros((n, k, R.shape[2], 2), dtype=np.float32)
    for a in range(n):
        d = D[a]
        cen = [int(d.sum(-1).argmin())]
        while len(cen) < k:
            cen.append(int(d[:, cen].min(-1).argmax()))
        for _ in range(iters):
            assign = d[:, cen].argmin(-1)
            new = []
            for c in range(k):
                mem = np.where(assign == c)[0]
                new.append(int(mem[d[np.ix_(mem, mem)].sum(-1).argmin()]) if len(mem) else cen[c])
            if new == cen:
                break
            cen = new
        assign = d[:, cen].argmin(-1)
        order = np.argsort(-np.bincount(assign, minlength=k))
        out[a] = R[a, [cen[c] for c in order]]
    return out


def reorder_medoid_first(R6):
    """6개 그대로, medoid 를 맨 앞으로."""
    m = medoid_idx(R6)
    n = R6.shape[0]
    out = np.empty_like(R6)
    for a in range(n):
        rest = [i for i in range(R6.shape[1]) if i != m[a]]
        out[a] = R6[a, [m[a]] + rest]
    return out


def variants(RG, RM, ns=(12, 24)):
    """RG (n,N,80,2) greedy 기반 롤아웃, RM (n,6,80,2) MBR 기반 기본 6개(없으면 None). -> {이름: (n,6,80,2)}"""
    N = RG.shape[1]
    V = {'V0': RG[:, :6], 'V2_med6': reorder_medoid_first(RG[:, :6])}
    for m in ns:
        if m > N or m < 12:
            continue
        sub = RG[:, :m]
        med = sub[np.arange(len(sub)), medoid_idx(sub)][:, None]
        V[f'V3a_med{m}'] = np.concatenate([med, RG[:, 1:6]], 1)
        V[f'V3b_kmed{m}'] = np.concatenate([med, kmedoids_centers(sub, 5)], 1)
        V[f'V3c_mean{m}(참고)'] = np.concatenate([sub.mean(1, keepdims=True), RG[:, 1:6]], 1)
    if RM is not None:
        V['V1_mbr'] = RM
        V['V1V2_med6'] = reorder_medoid_first(RM)
        if N >= 12:
            C = np.concatenate([RM, RG[:, 6:]], 1)                          # MBR 롤아웃 + 기존 샘플 (N개)
            for m in ns:
                if m > N:
                    continue
                sub = C[:, :m]
                med = sub[np.arange(len(sub)), medoid_idx(sub)][:, None]
                V[f'C_V3a_med{m}'] = np.concatenate([med, C[:, 1:6]], 1)
                V[f'C_V3b_kmed{m}'] = np.concatenate([med, kmedoids_centers(sub, 5)], 1)
    return V


def load_gt(gt_dir):
    gt = {}
    for fn in sorted(f for f in os.listdir(gt_dir) if f.endswith('.pkl')):
        with open(os.path.join(gt_dir, fn), 'rb') as f:
            agent = pickle.load(f)['agent']
        ids_rule = eval_agent_indices(agent)
        gt_xy, gt_valid = gt_future(agent)
        gt[scene_key(fn)] = (ids_rule, gt_xy, gt_valid)
    return gt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--g', required=True)
    ap.add_argument('--m', default=None)
    ap.add_argument('--gt_dir', default=os.path.join(_ROOT, '..', 'data/processed/val_quick'))
    ap.add_argument('--boot', type=int, default=2000)
    ap.add_argument('--ns', type=int, nargs='+', default=[12, 24], help='V3 계열에서 쓸 롤아웃 개수들(12 이상)')
    ap.add_argument('--out', default=None, help='결과를 저장할 csv (선택)')
    args = ap.parse_args()

    G = np.load(args.g)
    M = np.load(args.m) if args.m else None
    gt = load_gt(os.path.abspath(args.gt_dir))
    stats = {}                                   # name -> list of (n, sum_ade1, sum_ade6) per scene
    scenes = []
    for scene in G['__scenes__'].tolist():
        ids = G[f'{scene}||ids']
        RG = G[f'{scene}||traj']
        RM = M[f'{scene}||traj'] if M is not None else None
        ids_rule, gt_xy, gt_valid = gt[scene]
        row = {int(a): r for r, a in enumerate(ids)}
        keep = [int(i) for i in ids_rule if gt_valid[i].any() and int(i) in row]
        if not keep:
            continue
        sel = np.array([row[i] for i in keep])
        V = variants(RG[sel], RM[sel] if RM is not None else None, args.ns)
        gxy = np.stack([gt_xy[i] for i in keep])                             # (n,80,2)
        gv = np.stack([gt_valid[i] for i in keep]).astype(np.float64)        # (n,80)
        scenes.append(scene)
        for name, R6 in V.items():
            dist = np.linalg.norm(R6.astype(np.float64) - gxy[:, None], axis=-1)      # (n,6,80)
            ade = (dist * gv[:, None]).sum(-1) / gv.sum(-1)[:, None]                  # (n,6)
            stats.setdefault(name, []).append((len(keep), ade[:, 0].sum(), ade.min(1).sum()))
    names = list(stats)
    arr = {k: np.array(v) for k, v in stats.items()}                         # (scenes,3)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(scenes), size=(args.boot, len(scenes)))

    def metrics(a, ix=None):
        a = a if ix is None else a[ix]
        n = a[..., 0].sum(-1)
        return a[..., 1].sum(-1) / n, a[..., 2].sum(-1) / n

    b1, b6 = metrics(arr['V0'])
    base_score = 0.5 * (b1 + b6)
    bb1, bb6 = metrics(arr['V0'], idx)
    rows = []
    print(f'씬 {len(scenes)}개, agent {int(arr["V0"][:, 0].sum())}명, 롤아웃 N={G[scenes[0] + "||traj"].shape[1]}')
    print(f'{"방식":22s} {"minADE1":>8s} {"minADE6":>8s} {"점수":>8s} | {"Δ점수(vs V0)":>12s} {"95% CI(paired)":>20s} {"Δ%":>6s}')
    for name in names:
        m1, m6 = metrics(arr[name])
        sc = 0.5 * (m1 + m6)
        d = 0.5 * ((metrics(arr[name], idx)[0] - bb1) + (metrics(arr[name], idx)[1] - bb6))
        lo, hi = np.percentile(d, [2.5, 97.5])
        sig = '*' if (lo > 0 or hi < 0) else ' '
        print(f'{name:22s} {m1:8.4f} {m6:8.4f} {sc:8.4f} | {sc - base_score:+12.4f} [{lo:+8.4f},{hi:+8.4f}]{sig} {100 * (sc - base_score) / base_score:+5.1f}%')
        rows.append((name, m1, m6, sc, sc - base_score, lo, hi))
    if args.out:
        import csv
        with open(args.out, 'w', newline='') as f:
            w = csv.writer(f); w.writerow(['name', 'minADE1', 'minADE6', 'score', 'd_score', 'ci_lo', 'ci_hi']); w.writerows(rows)


if __name__ == '__main__':
    main()
