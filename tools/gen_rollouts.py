"""
val 세트의 평가 대상 agent마다 롤아웃 여러 개를 만들어 저장한다(추론 방식 비교용, 오프라인 분석 입력).

  # G: 기본 6개(greedy 1 + 샘플 5, generate_submission과 동일) + 전부 샘플링한 6개짜리 배치를 --extra_batches 개 더 → N = 6*(1+extra)
  python tools/gen_rollouts.py --ckpt black_well/epoch=29.ckpt --beam 100 --seed 2026 --extra_batches 3 --out exp/roll/G_b100_s2026.npz
  # M: mode 0 을 MBR 디코딩으로 만든 기본 6개만
  python tools/gen_rollouts.py --ckpt black_well/epoch=29.ckpt --beam 100 --seed 2026 --mode0 mbr --out exp/roll/M_b100_s2026.npz

저장: '<scene>||ids'(평가 대상 agent 행 번호), '<scene>||traj'(n_agent, N, 80, 2). 롤아웃 0 = mode 0(greedy 또는 MBR),
1~5 = 샘플. 추가 배치는 시드 seed+idx+1000*j 로 전부 샘플링. 첫 6개는 eval_val.py 결과와 똑같이 재현된다.
"""
import argparse
import os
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
from challenge_rules import K_MODES  # noqa: E402


def infer_all_sampled(model, batch, num_agents, k, seed):
    """k개 replica를 전부 샘플링(greedy 행 없음)."""
    dec = model.encoder.agent_encoder
    torch.manual_seed(seed)
    dec.inference_sampling = 'sample'
    dec.inference_top1_row_mask = None
    try:
        with torch.no_grad():
            d = model.match_token_map(batch)
            d = model.sample_pt_pred(d)
            pred = model.inference(d)
            traj = pred['pred_traj'].view(k, num_agents, -1, 2)
    finally:
        dec.inference_sampling = 'top1'
    return traj.permute(1, 0, 2, 3).contiguous()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--data_dir', default=os.path.join(_ROOT, '..', 'data/processed/val_quick'))
    ap.add_argument('--config', default=os.path.join(_ROOT, 'configs/validation/val_make_q.yaml'))
    ap.add_argument('--beam', type=int, default=5)
    ap.add_argument('--temp', type=float, default=1.0)
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--extra_batches', type=int, default=0)
    ap.add_argument('--mode0', choices=['top1', 'mbr'], default='top1')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    model = build_model(args.config, args.ckpt, args.device)
    dec = model.encoder.agent_encoder
    dec.beam_size, dec.inference_temp, dec.mode0_decode = args.beam, args.temp, args.mode0
    ds = build_dataset(os.path.abspath(args.data_dir))
    ds.token_processor.noise = False
    n = len(ds) if not args.limit else min(args.limit, len(ds))
    arrays, scenes = {}, []
    t0 = time.time()
    for idx in range(n):
        np.random.seed(args.seed + idx)
        scene, ids, d0, num_agents = prepare_scene(ds, idx)
        if len(ids) == 0:
            continue
        ids_t = torch.from_numpy(ids)
        try:
            traj0 = infer_batch(model, make_batch(d0, K_MODES, args.device), num_agents, K_MODES, args.seed + idx)
        except RuntimeError as e:
            if 'out of memory' not in str(e).lower():
                raise
            torch.cuda.empty_cache()
            traj0 = infer_sequential(model, d0, num_agents, K_MODES, args.seed + idx, args.device)
        parts = [traj0[ids_t]]
        for j in range(1, args.extra_batches + 1):
            try:
                tj = infer_all_sampled(model, make_batch(d0, K_MODES, args.device), num_agents, K_MODES,
                                       args.seed + idx + 1000 * j)
            except RuntimeError as e:
                if 'out of memory' not in str(e).lower():
                    raise
                torch.cuda.empty_cache()
                tj = torch.stack([infer_all_sampled(model, make_batch(d0, 1, args.device), num_agents, 1,
                                                    args.seed + idx + 1000 * j + 7 * m)[:, 0] for m in range(K_MODES)], dim=1)
            parts.append(tj[ids_t])
        traj = torch.cat(parts, dim=1).cpu().numpy().astype(np.float32)
        assert np.isfinite(traj).all(), scene
        arrays[f'{scene}||ids'] = ids
        arrays[f'{scene}||traj'] = traj
        scenes.append(scene)
        torch.cuda.empty_cache()
        if (idx + 1) % 100 == 0:
            print(f'  [{idx + 1}/{n}] {(time.time() - t0) / 60:.1f}분 경과', flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(args.out, __scenes__=np.array(scenes), **arrays)
    print(f'[done] {args.out}: 씬 {len(scenes)}개, 롤아웃/agent = {6 * (1 + args.extra_batches)}, '
          f'beam={args.beam}, mode0={args.mode0} ({(time.time() - t0) / 60:.1f}분)', flush=True)


if __name__ == '__main__':
    main()
