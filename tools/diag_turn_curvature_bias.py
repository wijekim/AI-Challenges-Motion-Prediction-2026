"""
회전(turn) eval-target 에이전트에 대해, 모델이 실제로 굴린 rollout이 GT보다
"더 도는지/덜 도는지"(bias)와 "얼마나 들쭉날쭉한지"(variance)를 숫자로 측정.

방법: GT/예측 모두 (x,y) 연속점 차분으로 heading을 유도한 뒤, 유효한 미래 구간
전체의 부호 있는 순변화량(net signed heading change, deg)을 비교한다.
  err = pred_net - gt_net   (양수=더 돎/과회전, 음수=덜 돎/과소회전)
top1(mode 0, 결정적) 과 best-of-6(6개 모드 중 |err| 최소)을 같이 본다 —
  best-of-6도 나쁘면 "모델이 애초에 그 회전량을 표현 못함"(vocabulary/용량 문제)에
  가깝고, top1만 나쁘고 best-of-6은 괜찮으면 "표현은 하는데 확신을 못 함"(순위/보정
  문제, 오버샘플링/학습노출로 개선 여지가 더 큼)에 가깝다.

evaluation/generate_submission.py 의 build_model/build_dataset/prepare_scene/
make_batch/infer_batch 를 그대로 재사용(추론 파이프라인 중복 구현 방지).

Usage:
  python tools/diag_turn_curvature_bias.py --ckpt checkpoints/baseline.ckpt --limit 300
  python tools/diag_turn_curvature_bias.py --ckpt freez_road/epoch=16.ckpt --limit 300
"""
import argparse
import os
import pickle
import sys

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, 'evaluation'))

import generate_submission as gs  # noqa: E402
from challenge_rules import _np  # noqa: E402
from analyze_scenario_types import _classify_track  # noqa: E402

NUM_HIST = 11


def wrap(rad):
    return (rad + np.pi) % (2 * np.pi) - np.pi


def net_signed_change(xy, stride=5, min_step_m=0.3):
    """0.1s 프레임 간 순간 헤딩은 저속 구간에서 위치 잡음만으로 발산하므로,
    토큰 해상도(SHIFT=5, 0.5s)와 맞춘 stride로 헤딩을 추정하고, 그마저도
    이동거리가 min_step_m 미만인(사실상 정차) 구간은 헤딩이 안 정의되므로 버린다."""
    if len(xy) < stride * 2:
        return None
    idxs = np.arange(0, len(xy), stride)
    if len(idxs) < 3:
        return None
    pts = xy[idxs]
    d = pts[1:] - pts[:-1]
    step_len = np.linalg.norm(d, axis=-1)
    keep = step_len >= min_step_m
    if keep.sum() < 2:
        return None
    h = np.arctan2(d[keep, 1], d[keep, 0])
    if len(h) < 2:
        return None
    return float(wrap(h[1:] - h[:-1]).sum())


def deg(x):
    return np.degrees(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default=os.path.join(_ROOT, 'configs/validation/val_make.yaml'))
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--data_dir', default=os.path.join(_ROOT, 'data/processed/val_new'))
    ap.add_argument('--limit', type=int, default=300)
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--device', default='cuda:0')
    args = ap.parse_args()

    model = gs.build_model(args.config, args.ckpt, args.device)
    ds = gs.build_dataset(args.data_dir)
    ds.token_processor.noise = False
    n = min(len(ds), args.limit)
    print(f'ckpt={args.ckpt}  scenes={n} (of {len(ds)})')

    top1_err = {'turn_left': [], 'turn_right': [], 'uturn': []}
    best_err = {'turn_left': [], 'turn_right': [], 'uturn': []}

    for idx in range(n):
        scene, ids, d0, num_agents = gs.prepare_scene(ds, idx)
        if len(ids) == 0:
            continue
        raw_path = ds.raw_paths[idx]
        with open(raw_path, 'rb') as f:
            raw = pickle.load(f)
        gt_pos = _np(raw['agent']['position'])[:, :, :2].astype(np.float64)
        gt_valid = _np(raw['agent']['valid_mask']).astype(bool)
        gt_heading = _np(raw['agent']['heading']).astype(np.float64)

        try:
            batch = gs.make_batch(d0, 6, args.device)
            traj = gs.infer_batch(model, batch, num_agents, 6, args.seed + idx)
        except RuntimeError as e:
            if 'out of memory' not in str(e).lower():
                raise
            torch.cuda.empty_cache()
            print(f'  [warn] OOM at {scene} -> sequential fallback')
            traj = gs.infer_sequential(model, d0, num_agents, 6, args.seed + idx, args.device)
        traj = traj.cpu().numpy().astype(np.float64)   # (A, 6, 80, 2)

        for a in ids:
            a = int(a)
            fut_valid = gt_valid[a, NUM_HIST:91]
            fut_gt = gt_pos[a, NUM_HIST:91]
            label = _classify_track(fut_gt, gt_heading[a, NUM_HIST:91], fut_valid, 80)
            if label not in top1_err:
                continue
            valid_gt_seg = fut_gt[fut_valid]
            gt_net = net_signed_change(valid_gt_seg)
            if gt_net is None or abs(gt_net) < np.radians(5):
                continue

            errs = []
            for m in range(6):
                pred_seg = traj[a, m][fut_valid]
                pred_net = net_signed_change(pred_seg)
                if pred_net is None:
                    continue
                errs.append(pred_net - gt_net)
            if not errs:
                continue
            top1_err[label].append(errs[0])
            best_err[label].append(min(errs, key=lambda e: abs(e)))

        if (idx + 1) % 50 == 0:
            print(f'  [{idx+1}/{n}] 처리 중...')

    print(f'\n=== {os.path.basename(args.ckpt)} (config={os.path.basename(args.config)}) ===')
    print(f'{"label":<11}{"n":>5}{"top1 median(deg)":>19}{"top1 IQR25/75":>18}'
         f'{"top1 mean/std":>18}{"best6 median|err|":>19}')
    for label in top1_err:
        t1 = np.asarray(top1_err[label])
        bo = np.asarray(best_err[label])
        if len(t1) == 0:
            print(f'{label:<11}  (샘플 없음)')
            continue
        t1d, bod = deg(t1), deg(np.abs(bo))
        q25, q75 = np.percentile(t1d, [25, 75])
        print(f'{label:<11}{len(t1):>5}{np.median(t1d):>+19.1f}'
             f'{f"[{q25:+.0f},{q75:+.0f}]":>18}'
             f'{f"{t1d.mean():+.1f}/{t1d.std():.1f}":>18}'
             f'{np.median(bod):>19.1f}')


if __name__ == '__main__':
    main()
