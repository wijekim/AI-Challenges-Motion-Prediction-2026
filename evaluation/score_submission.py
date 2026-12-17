"""제출물 원커맨드 채점 — 접수게이트 → minADE → Error Score 를 한 번에.

내부적으로 공식 스크립트를 순서대로 실행하고 결과를 JSON 하나로 합친다:
  ① validate_submission.py  (형식·커버리지·물리 게이트 — FAIL 이면 채점 없이 반려)
  ② evaluate_submission.py  (공식 지표 minADE_1 / minADE_6)
  ③ compute_error_score.py  (최종 Error Score — T_infer/FLOPs 는 제출 npz meta 의
                             self-report 가 기본, --timing/--flops 주면 재측정값 override)
각 단계의 로직·산출물은 해당 스크립트가 정본이며, 이 파일은 실행 순서와
결과 취합만 담당한다 (개별 실행 결과와 항상 동일).

사용:
  # 예선 — 제출 npz 하나로 Error Score 까지 (self-report T_infer/FLOPs 자동 사용)
  python score_submission.py --submission sub.npz [shard2.npz ...] \\
      --gt_pack gt/gt_pack.npz --manifest gt/manifest.json --out result.json
  # 본선 — 주최측 재측정값으로 override
  python score_submission.py ... --timing timing.json \\
      --flops flops.json --baseline_flops baseline_flops.json

출력(JSON): gates(PASS/FAIL+사유), minADE_1/6, minFDE_1/6, n_agents, n_scenes,
            T_infer_ms, time_penalty, flops_ratio, cutoff_pass, error_score
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))


def run(script, args_list):
    """공식 스크립트 실행 → (returncode, stdout+stderr)."""
    proc = subprocess.run([sys.executable, os.path.join(_HERE, script)] + args_list,
                          capture_output=True, text=True)
    return proc.returncode, (proc.stdout + proc.stderr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--submission', nargs='+', required=True)
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--gt_pack', default=None, help='GT 팩 npz (채점자)')
    ap.add_argument('--gt_dir', default=None, help='GT pkl 디렉토리 (모의채점)')
    ap.add_argument('--public_dir', default=None, help='물리검사(L3) 활성화용 public pkl 디렉토리')
    ap.add_argument('--timing', default=None, help='T_infer 측정 JSON (measure_inference_time.py 산출)')
    ap.add_argument('--flops', default=None, help='FLOPs 측정 JSON (measure_flops.py 산출)')
    ap.add_argument('--baseline_flops', default=None)
    ap.add_argument('--out', default='result.json')
    ap.add_argument('--out_prefix', default=None,
                    help='evaluate 산출물 접두어 (기본: <out> 옆에 생성)')
    args = ap.parse_args()
    if bool(args.gt_dir) == bool(args.gt_pack):
        print('--gt_pack 또는 --gt_dir 중 하나만 지정하세요'); sys.exit(2)

    result = {}

    # ── ① 접수 게이트 ──────────────────────────────────────────────────
    vargs = ['--submission'] + args.submission + ['--manifest', args.manifest]
    if args.public_dir:
        vargs += ['--public_dir', args.public_dir]
    code, log = run('validate_submission.py', vargs)
    print(log, end='')
    if code != 0:
        result['gates'] = 'FAIL'
        result['gate_log'] = log.strip().splitlines()[-8:]
        with open(args.out, 'w') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f'\n게이트 FAIL — 채점 없이 반려. -> {args.out}')
        sys.exit(1)
    result['gates'] = 'PASS'

    # ── ② 공식 지표 ────────────────────────────────────────────────────
    prefix = args.out_prefix or (os.path.splitext(args.out)[0] + '_eval')
    eargs = ['--submission'] + args.submission + ['--out_prefix', prefix]
    eargs += ['--gt_pack', args.gt_pack] if args.gt_pack else ['--gt_dir', args.gt_dir]
    code, log = run('evaluate_submission.py', eargs)
    print(log, end='')
    if code != 0:
        result['gates'] = 'FAIL'
        result['gate_log'] = log.strip().splitlines()[-8:]
        with open(args.out, 'w') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f'\n채점 거부(비정상 제출) — 반려. -> {args.out}')
        sys.exit(1)
    with open(prefix + '_metrics.json') as f:
        result.update(json.load(f))

    # ── ③ 최종 Error Score ─────────────────────────────────────────────
    # T_infer/FLOPs 소스: 제출 npz meta 의 self-report(예선) 가 기본,
    # --timing/--flops 가 주어지면 그 재측정값으로 override(본선).
    cargs = ['--metrics', prefix + '_metrics.json', '--submission'] + args.submission + \
            ['--out', prefix + '_error_score.json']
    if args.timing:
        cargs += ['--timing', args.timing]
    if args.flops and args.baseline_flops:
        cargs += ['--flops', args.flops, '--baseline_flops', args.baseline_flops]
    code, log = run('compute_error_score.py', cargs)
    print(log, end='')
    if code != 0:
        print('Error Score 산출 실패 — timing/flops JSON 형식을 확인하세요')
        sys.exit(1)
    with open(prefix + '_error_score.json') as f:
        result.update(json.load(f))

    with open(args.out, 'w') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f'\n=== 통합 결과 -> {args.out} ===')
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
