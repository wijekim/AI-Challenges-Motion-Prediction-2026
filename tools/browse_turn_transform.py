"""
회전 씬에 flip/time-stretch/curvature-scale을 적용했을 때 원본과 어떻게 다른지
겹쳐서 보는 인터랙티브 뷰어. 파일 저장 없음, 학습 파이프라인에 아직 안 들어간
turn_transforms.py의 순수 시각 검증용.

원본 = 회색 점선, 변형본 = 컬러 실선. 지도는 flip일 때만 같이 반전된 걸 그림
(stretch/curvature는 지도를 안 건드리므로 원본 지도 그대로).

사용법:
  python tools/browse_turn_transform.py --config configs/validation/val_make_train_viz.yaml --transform flip
  python tools/browse_turn_transform.py --config configs/validation/val_make_train_viz.yaml --transform stretch --factor 1.5
  python tools/browse_turn_transform.py --config configs/validation/val_make_train_viz.yaml --transform curvature --factor 1.3

조작: ← / → 이전/다음 회전 씬, q/Esc 종료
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
from analyze_scenario_types import _classify_track  # noqa: E402
import turn_transforms as tt  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
plt.switch_backend('TkAgg')

TRANSFORMS = {
    'flip': lambda d, f: tt.apply_flip(d),
    'stretch': lambda d, f: tt.apply_time_stretch(d, factor=f),
    'curvature': lambda d, f: tt.apply_curvature_scale(d, factor=f),
}


def render_compare(ax, orig, transformed, scenario_id, crop_radius, transform_name, factor):
    agent_o = orig['agent']
    agent_t = transformed['agent']
    pos_o = agent_o['position']
    if isinstance(pos_o, torch.Tensor):
        pos_o = pos_o.numpy()
    pos_t = agent_t['position']  # turn_transforms 결과는 이미 numpy
    av_index = int(agent_o['av_index'])
    valid_o = agent_o['valid_mask']
    if isinstance(valid_o, torch.Tensor):
        valid_o = valid_o.numpy()

    cx, cy = pos_o[av_index, 10, 0], pos_o[av_index, 10, 1]

    ax.clear()
    ax.set_facecolor('#F8FAFC')
    # flip은 지도도 같이 바뀌므로 transformed 쪽 데이터로, 나머지는 원본 지도로 그림
    map_source = transformed if transform_name == 'flip' else orig
    vs.draw_map(ax, map_source, cx, cy, crop_radius)

    n_agent = pos_o.shape[0]
    for a in range(n_agent):
        v = valid_o[a]
        if v.sum() < 2:
            continue
        color = '#DC2626' if a == av_index else vs.AGENT_COLORS.get(0, '#2563EB')
        ax.plot(pos_o[a, v, 0], pos_o[a, v, 1], '--', color='#94A3B8', linewidth=1.2, alpha=0.8, zorder=15)
        ax.plot(pos_t[a, v, 0], pos_t[a, v, 1], '-', color=color, linewidth=1.8, alpha=0.9, zorder=16)
        ax.plot(pos_o[a, v, 0][0], pos_o[a, v, 1][0], 'o', color='#1E293B', markersize=3, zorder=17)

    ax.set_xlim(cx - crop_radius, cx + crop_radius)
    ax.set_ylim(cy - crop_radius, cy + crop_radius)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.15, linewidth=0.5, color='#94A3B8')

    tag = transform_name if transform_name == 'flip' else f'{transform_name}(factor={factor})'
    legend = [
        plt.Line2D([0], [0], color='#94A3B8', linestyle='--', linewidth=1.5, label='original'),
        plt.Line2D([0], [0], color='#DC2626', linewidth=2, label=f'{tag} - ego'),
        plt.Line2D([0], [0], color='#2563EB', linewidth=2, label=f'{tag} - other'),
    ]
    ax.legend(handles=legend, loc='upper left', fontsize=9, framealpha=0.9, edgecolor='#E2E8F0')
    ax.set_title(f'{scenario_id}  |  transform={tag}',
                fontsize=10, fontweight='bold', color='#1E293B')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', type=str, required=True)
    ap.add_argument('--transform', choices=list(TRANSFORMS.keys()), required=True)
    ap.add_argument('--factor', type=float, default=1.5)
    ap.add_argument('--crop_radius', type=float, default=60)
    ap.add_argument('--max_scan', type=int, default=2000, help='회전 씬 찾으려고 훑을 최대 씬 수')
    args = ap.parse_args()

    config = load_config_act(args.config)
    dataset = MultiDataset(root=None, split='val',
                           raw_dir=config.Dataset.val_raw_dir,
                           processed_dir=config.Dataset.val_processed_dir,
                           transform=WaymoTargetBuilder(11, 80))
    print(f'데이터셋: {len(dataset)} 시나리오, 회전 씬 찾는 중...')

    turn_indices = []
    for i in range(min(len(dataset), args.max_scan)):
        d = dataset[i]
        av = int(d['agent']['av_index'])
        pos = d['agent']['position'][av, :, :2].numpy()
        heading = d['agent']['heading'][av].numpy()
        valid = d['agent']['valid_mask'][av].numpy()
        label = _classify_track(pos, heading, valid, 91)
        if label in ('turn_left', 'turn_right', 'uturn'):
            turn_indices.append(i)
    print(f'회전 씬 {len(turn_indices)}개 발견 (스캔 {min(len(dataset), args.max_scan)}개 중)')
    if not turn_indices:
        print('회전 씬을 못 찾았습니다. --max_scan을 늘려보세요.')
        return

    transform_fn = TRANSFORMS[args.transform]
    state = {'i': 0}
    fig, ax = plt.subplots(1, 1, figsize=(10, 10))

    def draw():
        idx = turn_indices[state['i']]
        data = dataset[idx]
        scenario_id = data.get('scenario_id', f'scenario_{idx}')
        transformed = transform_fn(data, args.factor)
        render_compare(ax, data, transformed, scenario_id, args.crop_radius, args.transform, args.factor)
        fig.canvas.draw_idle()
        print(f"[{state['i']+1}/{len(turn_indices)}] idx={idx} {scenario_id}")

    def on_key(event):
        if event.key == 'right':
            state['i'] = min(len(turn_indices) - 1, state['i'] + 1)
            draw()
        elif event.key == 'left':
            state['i'] = max(0, state['i'] - 1)
            draw()
        elif event.key in ('q', 'escape'):
            plt.close(fig)

    fig.canvas.mpl_connect('key_press_event', on_key)
    draw()
    plt.show()


if __name__ == '__main__':
    main()
