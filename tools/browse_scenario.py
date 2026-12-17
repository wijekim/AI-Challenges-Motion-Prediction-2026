"""
train/val 등 GT가 있는 pkl을 파일로 저장하지 않고, matplotlib 인터랙티브 창에서
좌우 화살표키로 scene을 넘겨가며 바로 보는 스크립트 (모델 추론 없음, GT만).
browse_submission.py와 같은 패턴 — visualize_scenario.py의 draw_map/draw_agents를
그대로 재사용하되 savefig 대신 같은 창을 계속 다시 그린다.

사용법:
  python tools/browse_scenario.py --config configs/validation/val_make_train_viz.yaml

조작:
  ← / →  : 이전/다음 scene
  q / Esc : 종료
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
from torch_geometric.loader import DataLoader  # noqa: E402
from smart.datasets.scalable_dataset import MultiDataset  # noqa: E402
from smart.transforms import WaymoTargetBuilder  # noqa: E402
from smart.utils.config import load_config_act  # noqa: E402

import visualize_scenario as vs  # noqa: E402  (matplotlib.use('Agg')를 내부에서 다시 호출함)
from analyze_scenario_types import _classify_track  # noqa: E402  (straight/turn_left/turn_right/uturn/stationary 분류 재사용)

import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.patches as mpatches  # noqa: E402
plt.switch_backend('TkAgg')  # vs가 Agg로 고정해둔 걸 인터랙티브 백엔드로 되돌림

ROAD_TYPE_LABELS = {
    'type_16_centerline':   'centerline',
    'type_2_dashed_white':  'dashed white',
    'type_3_dashed_yellow': 'dashed yellow',
    'type_8_solid_yellow':  'solid yellow',
    'type_9_solid_white':   'solid white',
    'type_12_edge':         'edge',
    'type_15_crosswalk':    'crosswalk',
}


def render_scene(ax, data, scenario_id, crop_radius, corner_text):
    agent = data['agent']
    position = agent['position']
    av_index = agent['av_index']
    if isinstance(position, torch.Tensor):
        position = position.cpu().numpy()
    if isinstance(av_index, torch.Tensor):
        av_index = av_index.item()

    ego_pos = position[av_index, 10, :2]
    cx, cy = ego_pos[0], ego_pos[1]

    ax.clear()
    ax.set_facecolor('#F8FAFC')
    vs.draw_map(ax, data, cx, cy, crop_radius)
    vs.draw_agents(ax, data, pred_traj=None, eval_mask_cat3=None)

    ax.set_xlim(cx - crop_radius, cx + crop_radius)
    ax.set_ylim(cy - crop_radius, cy + crop_radius)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.15, linewidth=0.5, color='#94A3B8')
    ax.tick_params(labelsize=7, colors='#64748B')

    agent_legend = [
        mpatches.Patch(facecolor=vs.AGENT_COLORS[0], label='Vehicle'),
        mpatches.Patch(facecolor=vs.AGENT_COLORS[1], label='Pedestrian'),
        mpatches.Patch(facecolor=vs.AGENT_COLORS[2], label='Cyclist'),
        mpatches.Patch(facecolor=vs.EGO_COLOR, label='Ego'),
        plt.Line2D([0], [0], color='#64748B', linestyle='--', linewidth=1.2, label='GT Future'),
    ]
    leg1 = ax.legend(handles=agent_legend, loc='upper left', fontsize=9,
                     framealpha=0.9, edgecolor='#E2E8F0', title='Agent')
    ax.add_artist(leg1)

    road_legend = [mpatches.Patch(facecolor=vs.MAP_COLORS[k][0], label=v)
                   for k, v in ROAD_TYPE_LABELS.items()]
    ax.legend(handles=road_legend, loc='lower left', fontsize=8,
             framealpha=0.9, edgecolor='#E2E8F0', title='Road type')

    agent_type = agent['type']
    category = agent['category']
    if isinstance(agent_type, torch.Tensor):
        agent_type = agent_type.cpu().numpy()
    if isinstance(category, torch.Tensor):
        category = category.cpu().numpy()
    n_veh = int((agent_type == 0).sum())
    n_ped = int((agent_type == 1).sum())
    n_cyc = int((agent_type == 2).sum())
    n_pred = int((category == 3).sum())

    # ego 기준 직진/회전/유턴/정차 분류 — analyze_scenario_types.py와 완전히 동일한 로직/임계값.
    valid_all = np.asarray(agent['valid_mask'])
    heading_all = agent['heading']
    if isinstance(heading_all, torch.Tensor):
        heading_all = heading_all.cpu().numpy()
    label = _classify_track(position[av_index, :, :2], heading_all[av_index], valid_all[av_index], valid_all.shape[1])

    ax.set_title(f'{scenario_id}  |  Agents: {len(agent_type)} (V:{n_veh} P:{n_ped} C:{n_cyc})  |  '
                f'category=3(eval target): {n_pred}  |  ego 분류: [{label}]',
                fontsize=10, fontweight='bold', color='#1E293B')

    if corner_text:
        ax.text(0.985, 0.985, corner_text, transform=ax.transAxes,
                fontsize=11, ha='right', va='top', fontweight='bold',
                color='#0F172A', linespacing=1.5, zorder=40,
                bbox=dict(boxstyle='round,pad=0.5', facecolor='white',
                          edgecolor='#334155', linewidth=1.2, alpha=0.9))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', type=str, required=True,
                    help='val_raw_dir가 보고싶은 pkl 디렉토리를 가리키는 config')
    ap.add_argument('--crop_radius', type=float, default=60)
    args = ap.parse_args()

    config = load_config_act(args.config)
    dataset = MultiDataset(root=None, split='val',
                           raw_dir=config.Dataset.val_raw_dir,
                           processed_dir=config.Dataset.val_processed_dir,
                           transform=WaymoTargetBuilder(11, 80))
    print(f'데이터셋: {len(dataset)} 시나리오')

    state = {'i': 0}
    fig, ax = plt.subplots(1, 1, figsize=(10, 10))

    def load_and_draw():
        i = state['i']
        data = dataset[i]
        scenario_id = data.get('scenario_id', f'scenario_{i}')
        try:
            info = vs.parse_pkl_name(dataset.raw_paths[i])
            corner_text = vs.make_corner_text(info)
        except Exception:
            corner_text = None
        render_scene(ax, data, scenario_id, args.crop_radius, corner_text)
        fig.canvas.draw_idle()
        print(f"[{i+1}/{len(dataset)}] {scenario_id}")

    def on_key(event):
        if event.key == 'right':
            state['i'] = min(len(dataset) - 1, state['i'] + 1)
            load_and_draw()
        elif event.key == 'left':
            state['i'] = max(0, state['i'] - 1)
            load_and_draw()
        elif event.key in ('q', 'escape'):
            plt.close(fig)

    fig.canvas.mpl_connect('key_press_event', on_key)
    load_and_draw()
    plt.show()


if __name__ == '__main__':
    main()
