"""최종 Error Score 산출 (2차 평가).

T_infer / FLOPs 의 소스는 두 가지 — 우선순위대로:
  1) --timing / --flops JSON (주최측 재측정값) → 주어지면 이걸로 override (본선)
  2) 제출 npz 의 __meta_json__ self-report (t_infer_ms·flops_gflops)     (예선)
     generate_submission.py 가 생성 시 자동 기록한 값.

  # 예선(self-report 사용) — 제출 npz 만 있으면 됨
  python compute_error_score.py --metrics <..._metrics.json> --submission sub.npz \
      [--out error_score.json]
  # 본선(주최측 재측정으로 override)
  python compute_error_score.py --metrics <..._metrics.json> --timing timing.json \
      [--flops participant_flops.json --baseline_flops baseline_flops.json]

  Error Score = 1/2 * (minADE_1 + minADE_6) * (1 + max(0, T_infer - 100) / 200)
  - T_infer: scene 당 k=6 추론시간 평균(ms, RTX 4090)
  - 1차 Cut-off: FLOPs(참가자)/FLOPs(baseline) <= 3 이어야 통과
  - 점수가 낮을수록 우수
"""
import argparse
import json

import numpy as np

from challenge_rules import (BASELINE_GFLOPS, FLOPS_CUTOFF_RATIO, TIME_FREE_MS,
                             TIME_PENALTY_DIV, error_score)


def read_meta(paths):
    """제출 npz 들에서 __meta_json__ 을 읽어 반환 (self-report 담긴 shard 우선)."""
    meta = {}
    for p in paths or []:
        with np.load(p, allow_pickle=False) as z:
            if '__meta_json__' not in z.files:
                continue
            try:
                m = json.loads(str(z['__meta_json__']))
            except Exception:
                continue
            if 't_infer_ms' in m or not meta:   # self-report 있는 shard 채택
                meta = m
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--metrics', required=True)
    ap.add_argument('--submission', nargs='+', default=None,
                    help='제출 npz (meta 의 self-report T_infer/FLOPs 소스, 예선)')
    ap.add_argument('--timing', default=None,
                    help='T_infer 측정 JSON (주최측 재측정 — 주어지면 meta 대신 사용, 본선)')
    ap.add_argument('--flops', default=None)
    ap.add_argument('--baseline_flops', default=None)
    ap.add_argument('--out', default='error_score.json')
    args = ap.parse_args()

    with open(args.metrics) as f:
        m = json.load(f)
    meta = read_meta(args.submission)

    # ── T_infer 소스 결정: 재측정(--timing) > self-report(meta) ──────────────
    if args.timing:
        with open(args.timing) as f:
            t_infer = float(json.load(f)['T_infer_mean_ms'])
        t_source = 'remeasured'
    elif meta.get('t_infer_ms') is not None:
        t_infer = float(meta['t_infer_ms'])
        t_source = 'self-report'
    else:
        print('T_infer 없음: --timing 또는 self-report 담긴 --submission 이 필요합니다')
        result = {'minADE_1': m['minADE_1'], 'minADE_6': m['minADE_6'],
                  'T_infer_ms': None, 'error_score': None}
        with open(args.out, 'w') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        return

    result = {
        'minADE_1': m['minADE_1'],
        'minADE_6': m['minADE_6'],
        'T_infer_ms': t_infer,
        'T_infer_source': t_source,
        'time_penalty': 1.0 + max(0.0, t_infer - TIME_FREE_MS) / TIME_PENALTY_DIV,
    }

    # ── 1차 평가 (Cut-off): 재측정 flops(파일) > self-report flops(meta) ──────
    ratio = None
    if args.flops and args.baseline_flops:
        with open(args.flops) as f:
            pf = json.load(f)
        with open(args.baseline_flops) as f:
            bf = json.load(f)
        ratio = pf['flops_per_scene_mean'] / bf['flops_per_scene_mean']
        result['flops_source'] = 'remeasured'
    elif meta.get('flops_gflops') is not None:
        ratio = float(meta['flops_gflops']) / BASELINE_GFLOPS
        result['flops_source'] = 'self-report'
    if ratio is not None:
        result['flops_ratio'] = ratio
        result['cutoff_pass'] = bool(ratio <= FLOPS_CUTOFF_RATIO)
        if not result['cutoff_pass']:
            result['error_score'] = None
            print(f"1차 평가 탈락: FLOPs {ratio:.2f}x > {FLOPS_CUTOFF_RATIO}x")
            with open(args.out, 'w') as f:
                json.dump(result, f, indent=2, ensure_ascii=False)
            return

    result['error_score'] = error_score(m['minADE_1'], m['minADE_6'], t_infer)

    print('=== 최종 평가 ===')
    print(f"  minADE_1     = {result['minADE_1']:.4f} m")
    print(f"  minADE_6     = {result['minADE_6']:.4f} m")
    print(f"  T_infer      = {result['T_infer_ms']:.1f} ms "
          f"(penalty x{result['time_penalty']:.3f}, {t_source})")
    if 'flops_ratio' in result:
        print(f"  FLOPs ratio  = {result['flops_ratio']:.2f}x (cut-off {FLOPS_CUTOFF_RATIO}x) -> 통과 "
              f"({result['flops_source']})")
    print(f"  Error Score  = {result['error_score']:.4f}  (낮을수록 우수)")
    with open(args.out, 'w') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"-> {args.out}")


if __name__ == '__main__':
    main()
