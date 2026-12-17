"""
공식 파이프라인(generate_submission의 추론 + evaluate_submission의 채점)으로 val 세트를 채점한다.
여러 (체크포인트, 시드, 에이전트 노이즈) 조합을 한 프로세스에서 순차 실행 — 모듈 import를 한 번만 해서
실행 중에 소스가 바뀌어도 영향을 받지 않는다.

  python tools/eval_val.py --data_dir data/processed/val_quick --outdir exp/val \
      --jobs "bw29_s2026:black_well/epoch=29.ckpt:2026:off" "bw29_noise:black_well/epoch=29.ckpt:2026:on"

job = "이름:체크포인트:시드:noise(on|off)[:beam=N,temp=T]".  마지막 필드는 추론 샘플링 옵션(선택).
  noise = TokenProcessor.noise(에이전트 history 토큰화 때의 top-5 랜덤 선택). generate_submission/val.py는
  이 값을 건드리지 않아서, 기본값(True)이면 평가에도 노이즈가 섞인다 → 여기서 명시적으로 지정한다.
결과: <outdir>/<이름>_metrics.json, <이름>_per_scene.csv, <이름>.npz(예측; --keep_npz 일 때만)
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, os.path.join(_ROOT, 'evaluation'))
sys.path.insert(0, _ROOT)

from generate_submission import (build_dataset, build_model, infer_batch,  # noqa: E402
                                 infer_sequential, make_batch, prepare_scene)
from challenge_rules import K_MODES, NUM_FUTURE_STEPS  # noqa: E402


def run_job(name, ckpt, seed, noise, args, opts=None):
    out_prefix = os.path.join(args.outdir, name)
    if os.path.exists(out_prefix + '_metrics.json') and not args.force:
        print(f'[skip] {name} (이미 있음)', flush=True)
        return
    t0 = time.time()
    model = build_model(args.config, ckpt, args.device)
    dec = model.encoder.agent_encoder
    for k, v in (opts or {}).items():          # 추론 샘플링 옵션: beam(top-k 풀 크기), temp(샘플링 온도)
        if k == 'beam':
            dec.beam_size = int(v)
        elif k == 'temp':
            dec.inference_temp = float(v)
        else:
            raise SystemExit(f'알 수 없는 옵션 {k}')
    ds = build_dataset(args.data_dir)
    ds.token_processor.noise = (noise == 'on')
    arrays, scenes = {}, []
    n = len(ds) if not args.limit else min(args.limit, len(ds))
    for idx in range(n):
        np.random.seed(seed + idx)            # 노이즈 on 일 때 재현 가능하게(numpy는 torch 시드와 별개)
        scene, ids, d0, num_agents = prepare_scene(ds, idx)
        if len(ids) == 0:
            traj_np = np.zeros((0, K_MODES, NUM_FUTURE_STEPS, 2), dtype=np.float32)
        else:
            try:
                batch = make_batch(d0, K_MODES, args.device)
                traj = infer_batch(model, batch, num_agents, K_MODES, seed + idx)
            except RuntimeError as e:
                if 'out of memory' not in str(e).lower():
                    raise
                torch.cuda.empty_cache()
                traj = infer_sequential(model, d0, num_agents, K_MODES, seed + idx, args.device)
            traj_np = traj[torch.from_numpy(ids)].cpu().numpy().astype(np.float32)
            assert np.isfinite(traj_np).all(), f'NaN/Inf {scene}'
        arrays[f'{scene}||ids'] = ids
        arrays[f'{scene}||traj'] = traj_np
        scenes.append(scene)
        if args.empty_cache:
            torch.cuda.empty_cache()
    npz = out_prefix + '.npz'
    np.savez(npz, __scenes__=np.array(scenes), __meta_json__=np.array(json.dumps(
        {'format_version': '1.0', 'k': K_MODES, 'seed': seed, 'ckpt': os.path.basename(ckpt)})), **arrays)
    gt_dir = args.data_dir
    if args.limit:                                   # 일부만 추론했으면 그 씬만 GT로 채점(스모크테스트용)
        gt_dir = out_prefix + '_gt'
        os.makedirs(gt_dir, exist_ok=True)
        for s in scenes:
            dst = os.path.join(gt_dir, s + '.pkl')
            if not os.path.lexists(dst):
                os.symlink(os.path.join(args.data_dir, s + '.pkl'), dst)
    r = subprocess.run([sys.executable, os.path.join(_ROOT, 'evaluation', 'evaluate_submission.py'),
                        '--submission', npz, '--gt_dir', gt_dir, '--out_prefix', out_prefix],
                       capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-800:], r.stderr[-800:])
        raise SystemExit(f'evaluate_submission 실패: {name}')
    with open(out_prefix + '_metrics.json') as f:
        m = json.load(f)
    print(f'[done] {name:28s} minADE1={m["minADE_1"]:.4f} minADE6={m["minADE_6"]:.4f} '
          f'agents={m["n_agents"]} ({(time.time()-t0)/60:.1f}분)', flush=True)
    if not args.keep_npz:
        os.remove(npz)
    del model
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_dir', default=os.path.join(_ROOT, '..', 'data/processed/val_quick'))
    ap.add_argument('--config', default=os.path.join(_ROOT, 'configs/validation/val_make_q.yaml'))
    ap.add_argument('--outdir', default=os.path.join(_ROOT, 'exp/val'))
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--jobs', nargs='+', required=True)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--keep_npz', action='store_true')
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--empty_cache', action='store_true', default=True)
    args = ap.parse_args()
    args.data_dir = os.path.abspath(args.data_dir)
    os.makedirs(args.outdir, exist_ok=True)
    for j in args.jobs:
        parts = j.split(':')
        name, ckpt, seed, noise = parts[:4]
        assert noise in ('on', 'off'), j
        opts = dict(kv.split('=') for kv in parts[4].split(',')) if len(parts) > 4 and parts[4] else {}
        run_job(name, os.path.abspath(ckpt), int(seed), noise, args, opts)


if __name__ == '__main__':
    main()
