"""
agent_decoder.py의 실제 드롭아웃 로직(mask_a2a = mask & keep, keep = rand>=p,
ego는 강제로 keep) 그대로 재현해서, 어떤 에이전트가 a2a_attn 그래프에서
빠지는지 지도 위에서 직접 확인하는 뷰어. 파일 저장 없음, 학습에는 영향 없음
(순수 시각 검증용).

t=10(현재 시점) 스냅샷 기준으로:
  - 회색 가는 선 = a2a_radius 이내라 원래는 상호작용 후보였던 쌍(전부)
  - 파란 굵은 선 = 드롭아웃 이후에도 살아남은 실제 엣지(양쪽 다 keep)
  - 회색 점선(옅게) = 드롭아웃으로 끊어진 엣지(한쪽 이상 drop)
  - 회색 X 마커 = 이번에 드롭된 에이전트, 별 마커 = ego(항상 keep)

사용법:
  python tools/browse_agent_dropout.py --config configs/validation/val_make_train_viz.yaml --p 0.1

조작:
  ← / →  : 이전/다음 scene
  r      : 같은 scene에서 드롭아웃을 다시 랜덤 추첨
  q/Esc  : 종료
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use('Agg')

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)
sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from smart.datasets.scalable_dataset import MultiDataset  # noqa: E402
from smart.transforms import WaymoTargetBuilder  # noqa: E402
from smart.utils.config import load_config_act  # noqa: E402

import visualize_scenario as vs  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.patches as mpatches  # noqa: E402
plt.switch_backend('TkAgg')

CUR_STEP = 10


def _np(x):
    if isinstance(x, torch.Tensor):
        return x.cpu().numpy()
    return np.asarray(x)


def draw_dropout(ax, data, p, rng, crop_radius, a2a_radius):
    agent = data['agent']
    position = _np(agent['position'])
    valid = _np(agent['valid_mask'])
    av_index = int(_np(agent['av_index']))
    agent_type = _np(agent['type'])
    num_agent = position.shape[0]

    cur_valid = valid[:, CUR_STEP]
    pos_t = position[:, CUR_STEP, :2]
    cx, cy = pos_t[av_index, 0], pos_t[av_index, 1]

    # agent_decoder.py:332-335와 동일한 로직으로 재현
    keep = rng.random(num_agent) >= p
    keep[av_index] = True

    ax.clear()
    ax.set_facecolor('#F8FAFC')
    vs.draw_map(ax, data, cx, cy, crop_radius)

    # 과거 궤적(옅은 점선)으로 맥락 표시
    for a in range(num_agent):
        v = valid[a]
        if v.sum() < 2:
            continue
        ax.plot(position[a, v, 0], position[a, v, 1], '--', color='#CBD5E1',
                linewidth=0.8, alpha=0.6, zorder=5)

    valid_idx = np.where(cur_valid)[0]
    n_edge_candidate = 0
    n_edge_alive = 0
    for i_pos, a in enumerate(valid_idx):
        for b in valid_idx[i_pos + 1:]:
            d = np.linalg.norm(pos_t[a] - pos_t[b])
            if d > a2a_radius:
                continue
            n_edge_candidate += 1
            alive = keep[a] and keep[b]
            if alive:
                n_edge_alive += 1
                ax.plot([pos_t[a, 0], pos_t[b, 0]], [pos_t[a, 1], pos_t[b, 1]],
                       '-', color='#2563EB', linewidth=1.1, alpha=0.55, zorder=10)
            else:
                ax.plot([pos_t[a, 0], pos_t[b, 0]], [pos_t[a, 1], pos_t[b, 1]],
                       ':', color='#94A3B8', linewidth=0.8, alpha=0.5, zorder=6)

    n_dropped = 0
    for a in valid_idx:
        a = int(a)
        xy = pos_t[a]
        if a == av_index:
            ax.plot(*xy, marker='*', markersize=18, color=vs.EGO_COLOR,
                   markeredgecolor='#0F172A', markeredgewidth=1.0, zorder=20)
            continue
        color = vs.AGENT_COLORS.get(int(agent_type[a]), '#2563EB')
        if keep[a]:
            ax.plot(*xy, marker='o', markersize=8, color=color,
                   markeredgecolor='#0F172A', markeredgewidth=0.6, zorder=15)
        else:
            n_dropped += 1
            ax.plot(*xy, marker='o', markersize=8, color='white',
                   markeredgecolor=color, markeredgewidth=1.6, zorder=15)
            ax.plot(*xy, marker='x', markersize=9, color='#DC2626',
                   markeredgewidth=2.0, zorder=21)

    ax.set_xlim(cx - crop_radius, cx + crop_radius)
    ax.set_ylim(cy - crop_radius, cy + crop_radius)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.15, linewidth=0.5, color='#94A3B8')

    legend = [
        plt.Line2D([0], [0], marker='*', color='w', markerfacecolor=vs.EGO_COLOR,
                  markersize=14, label='ego (항상 keep)'),
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='#2563EB',
                  markeredgecolor='#0F172A', markersize=9, label='kept agent'),
        plt.Line2D([0], [0], marker='x', color='#DC2626', markersize=9,
                  markeredgewidth=2.0, linestyle='None', label='dropped agent'),
        plt.Line2D([0], [0], color='#2563EB', linewidth=1.4, label='a2a edge 생존'),
        plt.Line2D([0], [0], color='#94A3B8', linestyle=':', linewidth=1.2, label='a2a edge 끊김'),
    ]
    ax.legend(handles=legend, loc='upper left', fontsize=8.5, framealpha=0.9, edgecolor='#E2E8F0')

    scenario_id = data.get('scenario_id', '')
    ax.set_title(f'{scenario_id}  |  p={p}  |  t=10 유효 {len(valid_idx)}명 중 드롭 {n_dropped}명  |  '
                f'a2a 후보 엣지 {n_edge_candidate} -> 생존 {n_edge_alive}',
                fontsize=10, fontweight='bold', color='#1E293B')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', type=str, required=True)
    ap.add_argument('--p', type=float, default=0.1, help='드롭아웃 확률 (ADAPT 기본값 0.1)')
    ap.add_argument('--a2a_radius', type=float, default=60.0, help='configs의 decoder.a2a_radius와 맞출 것')
    ap.add_argument('--crop_radius', type=float, default=60)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    config = load_config_act(args.config)
    dataset = MultiDataset(root=None, split='val',
                           raw_dir=config.Dataset.val_raw_dir,
                           processed_dir=config.Dataset.val_processed_dir,
                           transform=WaymoTargetBuilder(11, 80))
    print(f'데이터셋: {len(dataset)} 시나리오, p={args.p}, a2a_radius={args.a2a_radius}m')

    state = {'i': 0, 'draw_seed': args.seed}
    fig, ax = plt.subplots(1, 1, figsize=(10, 10))

    def load_and_draw():
        i = state['i']
        data = dataset[i]
        rng = np.random.default_rng(state['draw_seed'] * 100003 + i)
        draw_dropout(ax, data, args.p, rng, args.crop_radius, args.a2a_radius)
        fig.canvas.draw_idle()
        scenario_id = data.get('scenario_id', f'scenario_{i}')
        print(f"[{i+1}/{len(dataset)}] {scenario_id}  (r=재추첨)")

    def on_key(event):
        if event.key == 'right':
            state['i'] = min(len(dataset) - 1, state['i'] + 1)
            load_and_draw()
        elif event.key == 'left':
            state['i'] = max(0, state['i'] - 1)
            load_and_draw()
        elif event.key == 'r':
            state['draw_seed'] += 1
            load_and_draw()
        elif event.key in ('q', 'escape'):
            plt.close(fig)

    fig.canvas.mpl_connect('key_press_event', on_key)
    load_and_draw()
    plt.show()


if __name__ == '__main__':
    main()
