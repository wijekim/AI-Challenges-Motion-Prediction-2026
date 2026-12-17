"""
제안한 geometric auxiliary loss(모델의 확률가중 예측위치 vs GT token_pos 오차)가
가중치 없이도 straight/turn/uturn 카테고리별로 얼마나 다른 총 기여도를 갖는지 측정.

"개수(직진이 압도적으로 많음)" 효과 vs "크기(회전/유턴에서 헷갈리면 오차가 훨씬 큼,
sparse vocabulary 때문)" 효과 중 뭐가 이기는지 직접 확인하는 게 목적.

agent_decoder.py/smart.py 파일은 전혀 수정하지 않음 — agent_token_embedding을
런타임에 몽키패치해서 필요한 중간값(agent_token_traj, 로컬 프레임 후보 궤적)만
캡처하고, 나머지는 training_step()과 동일한 순서로 실제 forward()를 그대로 호출.

Usage:
  python tools/diag_geoloss_by_category.py --ckpt checkpoints/baseline.ckpt --limit 500
"""
import argparse
import os
import pickle
import sys
from collections import defaultdict

import numpy as np
import torch
from torch_geometric.data import Batch

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, 'evaluation'))

from smart.utils.config import load_config_act  # noqa: E402
from smart.datasets.scalable_dataset import MultiDataset  # noqa: E402
from smart.transforms import WaymoTargetBuilder  # noqa: E402
from smart.model import SMART  # noqa: E402
from smart.utils.log import Logging  # noqa: E402
from challenge_rules import _np  # noqa: E402
from analyze_scenario_types import _classify_track  # noqa: E402

NUM_HIST = 11


def build_model(config_path, ckpt_path, device):
    cfg = load_config_act(config_path)
    model = SMART(cfg.Model)
    model.load_params_from_file(filename=ckpt_path, logger=Logging().log(level='DEBUG'))
    model.eval()
    return model.to(device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default=os.path.join(_ROOT, 'configs/validation/val_make.yaml'))
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--data_dir', default=os.path.join(_ROOT, 'data/processed/val_new'))
    ap.add_argument('--limit', type=int, default=500)
    ap.add_argument('--device', default='cuda:0')
    args = ap.parse_args()

    model = build_model(args.config, args.ckpt, args.device)

    # agent_decoder.py 파일은 안 건드리고, agent_token_embedding 호출 결과만 런타임에 가로챔
    dec = model.encoder.agent_encoder
    captured = {}
    orig_fn = dec.agent_token_embedding

    def wrapped(*a, **kw):
        out = orig_fn(*a, **kw)
        captured['agent_token_traj'] = out[1].detach()
        return out
    dec.agent_token_embedding = wrapped

    ds = MultiDataset(root=None, split='val', raw_dir=[args.data_dir], processed_dir=None,
                      transform=WaymoTargetBuilder(11, 80))
    ds.token_processor.noise = False
    n = min(len(ds), args.limit)
    print(f'scenes={n} (of {len(ds)})')

    sq_err_sum = defaultdict(float)
    count = defaultdict(int)
    skipped_insufficient = 0

    for idx in range(n):
        d0 = ds[idx]
        raw_path = ds.raw_paths[idx]
        with open(raw_path, 'rb') as f:
            raw = pickle.load(f)

        batch = Batch.from_data_list([d0]).to(args.device)
        batch['agent']['av_index'] = batch['agent']['av_index'] + batch['agent']['ptr'][:-1]

        with torch.no_grad():
            data = model.match_token_map(batch)
            data = model.sample_pt_pred(data)
            pred = model(data)

        next_token_prob = pred['next_token_prob']            # (A,T,token_size)
        next_token_eval_mask = pred['next_token_eval_mask']  # (A,T) bool
        agent_token_traj = captured['agent_token_traj']       # (A,T,token_size,4,2) local frame

        pos_a = data['agent']['token_pos']       # (A,T,2)
        head_a = data['agent']['token_heading']  # (A,T)

        probs = next_token_prob.softmax(-1)
        soft_local_contour = (probs[..., None, None] * agent_token_traj).sum(2)  # (A,T,4,2)
        soft_local_pos = soft_local_contour.mean(-2)                            # (A,T,2)

        cos, sin = head_a.cos(), head_a.sin()
        x = soft_local_pos[..., 0] * cos + soft_local_pos[..., 1] * (-sin)
        y = soft_local_pos[..., 0] * sin + soft_local_pos[..., 1] * cos
        soft_world_pos = torch.stack([x, y], dim=-1) + pos_a    # (A,T,2)

        gt_world_pos = pos_a.roll(shifts=-1, dims=1)
        sq_err = ((soft_world_pos - gt_world_pos) ** 2).sum(-1).cpu().numpy()   # (A,T)
        eval_mask_np = next_token_eval_mask.cpu().numpy()

        gt_pos_raw = _np(raw['agent']['position'])[:, :, :2].astype(np.float64)
        gt_heading_raw = _np(raw['agent']['heading']).astype(np.float64)
        gt_valid_raw = _np(raw['agent']['valid_mask']).astype(bool)

        num_agent = eval_mask_np.shape[0]
        for a in range(num_agent):
            if not eval_mask_np[a].any():
                continue
            label = _classify_track(gt_pos_raw[a, NUM_HIST:91], gt_heading_raw[a, NUM_HIST:91],
                                    gt_valid_raw[a, NUM_HIST:91], 80)
            if label == 'insufficient':
                skipped_insufficient += 1
                continue
            m = eval_mask_np[a]
            sq_err_sum[label] += float(sq_err[a, m].sum())
            count[label] += int(m.sum())

        if (idx + 1) % 100 == 0:
            print(f'  [{idx+1}/{n}] 처리 중...')

    print(f'\n분류 불가(insufficient) 스킵: {skipped_insufficient}')
    total_sum = sum(sq_err_sum.values())
    print(f'\n{"label":<12}{"n_step":>10}{"평균오차(m^2)":>15}{"총합 기여":>15}{"총합 비중":>10}')
    for label in ('straight', 'turn_left', 'turn_right', 'uturn', 'stationary'):
        if count.get(label, 0) == 0:
            continue
        avg = sq_err_sum[label] / count[label]
        share = sq_err_sum[label] / total_sum * 100
        print(f'{label:<12}{count[label]:>10}{avg:>15.4f}{sq_err_sum[label]:>15.2f}{share:>9.1f}%')

    n_straight = count.get('straight', 0)
    n_turn = count.get('turn_left', 0) + count.get('turn_right', 0) + count.get('uturn', 0)
    sum_straight = sq_err_sum.get('straight', 0)
    sum_turn = sq_err_sum.get('turn_left', 0) + sq_err_sum.get('turn_right', 0) + sq_err_sum.get('uturn', 0)
    print(f'\n스텝 개수 비율(직진:회전) = {n_straight}:{n_turn} ({n_straight/max(n_turn,1):.1f}배)')
    print(f'총 오차 기여 비율(직진:회전) = {sum_straight:.1f}:{sum_turn:.1f} ({sum_straight/max(sum_turn,1e-6):.1f}배)')
    if n_turn > 0 and sum_turn > 0:
        per_step_ratio = (sum_turn / n_turn) / max(sum_straight / max(n_straight, 1), 1e-9)
        print(f'스텝당 평균오차 비율(회전/직진) = {per_step_ratio:.1f}배')


if __name__ == '__main__':
    main()
