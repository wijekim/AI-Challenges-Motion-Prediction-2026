"""제출물 채점 — minADE_1 / minADE_6 (공식 지표 구현).

  python evaluate_submission.py \
      --submission submission.npz [shard2.npz ...] \
      --gt_dir <private_test_dir> \
      --out_prefix results/baseline

지표 정의 (공식):
  - 평가 agent  : challenge_rules 규칙 ∧ GT 미래 valid step >= 1
  - ADE(agent, mode) = mean_{t in GT valid steps} || pred_t - gt_t ||_2   (world xy, m)
  - minADE_1 = ADE(mode 0)            를 전체 평가 agent 에 대해 평균 (agent-weighted)
  - minADE_6 = min_{6 modes} ADE      를 전체 평가 agent 에 대해 평균
  - FDE 는 마지막 GT valid step 기준 (참고용)
누락 scene/agent, NaN, 형상 오류는 채점 거부(비정상 제출) 처리한다.
진단용으로 scene 단위 평균/중앙값도 함께 출력한다(공식 지표는 agent-weighted mean).
"""
import argparse
import csv
import json
import os
import pickle
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

from challenge_rules import (K_MODES, NUM_FUTURE_STEPS, eval_agent_indices,  # noqa: E402
                             gt_future, scene_key)


def load_submissions(paths):
    arrays, scenes, dup = {}, [], []
    for p in paths:
        with np.load(p, allow_pickle=False) as z:
            for k in z.files:
                if k == '__scenes__':
                    scenes.extend(z[k].tolist())
                elif k == '__meta_json__':
                    continue
                else:
                    if k in arrays:
                        dup.append(k)          # shard 간 중복 키 = 조용한 덮어쓰기 금지
                    arrays[k] = z[k]
    if dup:
        print(f'=== 제출물 비정상: shard 간 중복 키 {len(dup)}건 (예: {dup[:3]}) ===')
        sys.exit(1)
    return arrays, set(scenes)


def iter_gt(gt_dir=None, gt_pack=None):
    """(scene, agent_dict) 반복자.

    gt_pack(.npz, allow_pickle=False): torch·pickle 없이 채점 가능한 GT 팩 —
      '<scene>||pos'(A,91,2 f32) / '||valid'(A,91 bool) / '||type'(A, i8) / '||av'(int)
    gt_dir: GT 가 있는 pkl 디렉토리 (모의채점 시 val pkl 디렉토리; torch 필요할 수 있음)
    """
    if gt_pack:
        z = np.load(gt_pack, allow_pickle=False)
        for scene in sorted(z['__scenes__'].tolist()):
            yield scene, {'position': z[f'{scene}||pos'],
                          'valid_mask': z[f'{scene}||valid'],
                          'type': z[f'{scene}||type'],
                          'av_index': int(z[f'{scene}||av'])}
    else:
        for fn in sorted(f for f in os.listdir(gt_dir) if f.endswith('.pkl')):
            with open(os.path.join(gt_dir, fn), 'rb') as f:
                raw = pickle.load(f)
            yield scene_key(fn), raw['agent']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--submission', nargs='+', required=True)
    ap.add_argument('--gt_dir', default=None, help='GT pkl 디렉토리 (모의채점 시 val pkl)')
    ap.add_argument('--gt_pack', default=None, help='GT 팩 npz (채점자용 — torch/pickle 불필요)')
    ap.add_argument('--out_prefix', default='eval_result')
    args = ap.parse_args()
    if bool(args.gt_dir) == bool(args.gt_pack):
        print('--gt_dir 또는 --gt_pack 중 하나만 지정하세요'); sys.exit(2)

    sub, sub_scenes = load_submissions(args.submission)
    gt_items = list(iter_gt(args.gt_dir, args.gt_pack))

    problems = {'missing_scene': [], 'missing_agent': [], 'bad_shape': [], 'nan': []}
    ade1_all, ade6_all, fde1_all, fde6_all = [], [], [], []
    rows = []
    n_scored_scenes = 0

    for scene, agent in gt_items:
        ids_rule = eval_agent_indices(agent)
        gt_xy, gt_valid = gt_future(agent)                       # (A,80,2), (A,80)
        score_ids = [int(i) for i in ids_rule if gt_valid[i].any()]
        if len(score_ids) == 0:
            rows.append([scene, 0, '', ''])
            continue
        if scene not in sub_scenes or f'{scene}||traj' not in sub:
            problems['missing_scene'].append(scene)
            continue

        ids_s = np.asarray(sub[f'{scene}||ids']).astype(np.int64)
        traj = np.asarray(sub[f'{scene}||traj'])
        if traj.ndim != 4 or traj.shape[1] != K_MODES or traj.shape[2] != NUM_FUTURE_STEPS \
                or traj.shape[3] != 2 or traj.shape[0] != len(ids_s):
            problems['bad_shape'].append(f'{scene}: ids={ids_s.shape} traj={traj.shape}')
            continue
        if len(set(ids_s.tolist())) != len(ids_s):
            problems['bad_shape'].append(f'{scene}: 중복 agent id')
            continue
        row_of = {int(a): r for r, a in enumerate(ids_s)}

        scene_a1, scene_a6 = [], []
        for aid in score_ids:
            if aid not in row_of:
                problems['missing_agent'].append(f'{scene}#agent{aid}')
                continue
            pred = traj[row_of[aid], :, :, :2].astype(np.float64)      # (6,80,2)
            if not np.isfinite(pred).all():
                problems['nan'].append(f'{scene}#agent{aid}')
                continue
            valid = gt_valid[aid]                                       # (80,)
            gt = gt_xy[aid]                                             # (80,2)
            dist = np.linalg.norm(pred - gt[None], axis=-1)             # (6,80)
            ade = (dist * valid[None]).sum(-1) / valid.sum()            # (6,)
            last = int(np.where(valid)[0][-1])
            fde = dist[:, last]                                         # (6,)
            ade1_all.append(ade[0]);   ade6_all.append(ade.min())
            fde1_all.append(fde[0]);   fde6_all.append(fde.min())
            scene_a1.append(ade[0]);   scene_a6.append(ade.min())
        if scene_a1:
            n_scored_scenes += 1
            rows.append([scene, len(scene_a1),
                         f'{np.mean(scene_a1):.4f}', f'{np.mean(scene_a6):.4f}'])

    # ── 비정상 제출 검사 ────────────────────────────────────────────────────
    n_bad = sum(len(v) for v in problems.values())
    if n_bad:
        print('=== 제출물 비정상: 채점 거부 ===')
        for k, v in problems.items():
            if v:
                print(f'  {k}: {len(v)}건, 예: {v[:5]}')
        sys.exit(1)

    if not ade1_all:
        print('=== 채점 불가: 채점된 agent 0명 (GT 디렉토리/제출물이 비었거나 대응 scene 없음) ===')
        sys.exit(1)

    minade1 = float(np.mean(ade1_all))
    minade6 = float(np.mean(ade6_all))
    metrics = {
        'minADE_1': minade1,
        'minADE_6': minade6,
        'minFDE_1': float(np.mean(fde1_all)),
        'minFDE_6': float(np.mean(fde6_all)),
        'n_agents': len(ade1_all),
        'n_scenes_scored': n_scored_scenes,
        'n_scenes_total': len(gt_items),
        # 진단(공식 지표 아님): heavy-tail 확인용
        'diag_agent_median_ADE_6': float(np.median(ade6_all)),
        'diag_agent_p95_ADE_6': float(np.percentile(ade6_all, 95)),
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out_prefix)) or '.', exist_ok=True)
    with open(args.out_prefix + '_metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    with open(args.out_prefix + '_per_scene.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['scene', 'n_eval_agents', 'scene_minADE_1', 'scene_minADE_6'])
        w.writerows(rows)

    print('=== 공식 지표 (agent-weighted mean) ===')
    print(f"  minADE_1 = {minade1:.4f} m")
    print(f"  minADE_6 = {minade6:.4f} m")
    print(f"  (참고) minFDE_1 = {metrics['minFDE_1']:.4f}  minFDE_6 = {metrics['minFDE_6']:.4f}")
    print(f"  agents = {metrics['n_agents']}, scenes = {n_scored_scenes}/{len(gt_items)}")
    print(f"  진단: agent median ADE_6 = {metrics['diag_agent_median_ADE_6']:.4f}, "
          f"p95 = {metrics['diag_agent_p95_ADE_6']:.4f}")
    print(f"-> {args.out_prefix}_metrics.json / _per_scene.csv")


if __name__ == '__main__':
    main()
