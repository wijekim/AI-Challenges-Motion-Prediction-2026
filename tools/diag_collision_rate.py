"""
씬 전체 에이전트를 동시에 롤아웃한 뒤, "GT에는 없는데 예측에서만 나타나는
충돌"을 세는 상호작용 정합성(interactive realism) 진단. 지금까지 잰
개별 궤적 curvature 정확도(kinematic)와는 완전히 다른 축 — WOSAC의
interactive 지표(충돌 없음)에 해당.

방법:
  각 미래 스텝(t=11..90)마다 유효한 에이전트 쌍의 중심간 거리를 재고,
  두 에이전트의 반지름 합(원형 근사, veh/ped/cyc별 길이/2)보다 가까우면
  "충돌"로 집계. GT에서도 나타나는 (agent_pair, t)는 애초에 밀집상황이라
  실제로 그럴 수 있으니 제외하고, 예측에만 있는 경우만 "잘못된 충돌"로 셈.
  ego-기준 straight/turn 씬으로 나눠서 충돌률을 비교.

evaluation/generate_submission.py 의 추론 파이프라인 재사용.

Usage:
  python tools/diag_collision_rate.py --ckpt checkpoints/baseline.ckpt --limit 300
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
# veh/ped/cyc: (half_length, half_width) — preprocess.py match_token의 length/width 상수 재사용.
# 원형(반지름=길이/2) 근사는 옆차선 나란히 주행도 충돌로 오판하므로(실측으로 확인),
# heading 방향의 타원(장축=길이/2, 단축=폭/2)으로 방향성을 반영해 근사한다.
SHAPE_BY_TYPE = {0: (2.4, 1.0), 1: (0.5, 0.5), 2: (1.0, 0.5)}
EXCLUDED_TYPES = (3,)                        # background/unknown 제외 (challenge_rules와 동일)


def heading_series_from_xy(xy, valid, init_heading=0.0, min_step=0.3):
    """예측 궤적은 heading이 없으므로 연속점 차분으로 유도. 저속(잡음 지배) 구간은
    직전 유효 heading을 그대로 이어받아(carry-forward) 발산을 막는다.
    한 번도 min_step 이상 움직이지 않으면(정지 에이전트) init_heading(과거 관측치)을
    끝까지 사용 — 기본값 0을 쓰면 실제 방향과 무관한 동쪽으로 고정되는 버그가 생김."""
    T = xy.shape[0]
    heading = np.full(T, init_heading, dtype=np.float64)
    last = init_heading
    for t in range(T - 1):
        if not (valid[t] and valid[t + 1]):
            continue
        d = xy[t + 1] - xy[t]
        if np.linalg.norm(d) >= min_step:
            last = np.arctan2(d[1], d[0])
        if last is not None:
            heading[t] = last
    if last is not None:
        heading[T - 1] = last
    return heading


def ellipse_radius(theta_rel, half_len, half_wid):
    c, s = np.cos(theta_rel), np.sin(theta_rel)
    denom = np.sqrt((c / half_len) ** 2 + (s / half_wid) ** 2)
    return 1.0 / np.maximum(denom, 1e-6)


def collision_events(pos, heading, valid, shape):
    """pos,heading:(A,T[,]) valid:(A,T)bool shape:(A,2)=(half_len,half_wid)
    -> set of (agent_a, agent_b, t). 두 에이전트를 각자의 heading 방향 타원으로
    근사해서, 중심간 거리가 두 타원의 (그 방향으로의) 반지름 합보다 작으면 충돌."""
    A, T, _ = pos.shape
    events = set()
    for t in range(T):
        idx = np.where(valid[:, t])[0]
        if len(idx) < 2:
            continue
        p = pos[idx, t]
        h = heading[idx, t]
        hl = shape[idx, 0]
        hw = shape[idx, 1]
        for ii in range(len(idx)):
            for jj in range(ii + 1, len(idx)):
                rel = p[jj] - p[ii]
                dist = np.linalg.norm(rel)
                if dist < 1e-6:
                    events.add((int(idx[ii]), int(idx[jj]), t))
                    continue
                dirn = np.arctan2(rel[1], rel[0])
                r_i = ellipse_radius(dirn - h[ii], hl[ii], hw[ii])
                r_j = ellipse_radius((dirn + np.pi) - h[jj], hl[jj], hw[jj])
                if dist < (r_i + r_j):
                    events.add((int(idx[ii]), int(idx[jj]), t))
    return events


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

    per_scene = {'straight': [], 'turn': [], 'stationary': []}
    gt_sanity_events_total = 0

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
        agent_type = _np(raw['agent']['type']).astype(np.int64)
        av_index = int(_np(raw['agent']['av_index']))

        keep_type = ~np.isin(agent_type, EXCLUDED_TYPES)
        shape = np.array([SHAPE_BY_TYPE.get(t, (1.5, 1.0)) for t in agent_type])

        fut_valid = gt_valid[:, NUM_HIST:91] & keep_type[:, None]
        fut_gt = gt_pos[:, NUM_HIST:91]
        fut_gt_heading = gt_heading[:, NUM_HIST:91]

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
        pred_top1 = traj[:, 0]                          # (A, 80, 2)
        pred_heading = np.stack([heading_series_from_xy(pred_top1[a], fut_valid[a],
                                                        init_heading=gt_heading[a, NUM_HIST - 1])
                                 for a in range(num_agents)], axis=0)

        gt_events = collision_events(fut_gt, fut_gt_heading, fut_valid, shape)
        pred_events = collision_events(pred_top1, pred_heading, fut_valid, shape)
        pred_only = pred_events - gt_events
        gt_sanity_events_total += len(gt_events)

        # ego 기준 회전/직진 분류로 씬 라벨링
        label = _classify_track(fut_gt[av_index], gt_heading[av_index, NUM_HIST:91],
                                fut_valid[av_index], 80)
        if label in ('turn_left', 'turn_right', 'uturn'):
            bucket = 'turn'
        elif label == 'straight':
            bucket = 'straight'
        elif label == 'stationary':
            bucket = 'stationary'
        else:
            bucket = None

        if bucket is not None:
            n_pairs = len(set((a, b) for a, b, t in pred_only))
            per_scene[bucket].append((len(pred_only), n_pairs))

        if (idx + 1) % 50 == 0:
            print(f'  [{idx+1}/{n}] 처리 중... (GT 자체 충돌 누적: {gt_sanity_events_total})')

    print(f'\n[sanity] GT 자체에서 발견된 충돌 이벤트 총합: {gt_sanity_events_total} '
         f'(0에 가까울수록 판정 방식이 정상)')

    print(f'\n=== {os.path.basename(args.ckpt)} — 예측에만 나타난 충돌 ("잘못된 충돌") ===')
    print(f'{"bucket":<12}{"n_scene":>8}{"충돌있는씬 비율":>16}{"씬당 평균 이벤트":>18}{"씬당 평균 쌍(pair)수":>20}')
    for bucket, vals in per_scene.items():
        if not vals:
            continue
        ev = np.array([v[0] for v in vals])
        pr = np.array([v[1] for v in vals])
        rate = (ev > 0).mean() * 100
        print(f'{bucket:<12}{len(vals):>8}{rate:>15.1f}%{ev.mean():>18.2f}{pr.mean():>20.2f}')


if __name__ == '__main__':
    main()
