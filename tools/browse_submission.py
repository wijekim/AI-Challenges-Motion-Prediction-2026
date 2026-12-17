"""
submission.npz를 파일로 저장하지 않고, matplotlib 인터랙티브 창에서 좌우 화살표키로
scene을 넘겨가며 바로 보는 스크립트. visualize_submission.py와 완전히 같은 렌더링
로직(k=6 모드, minADE1/6 표시)을 재사용하되, savefig 대신 같은 창을 계속 다시 그린다
(재추론도 없음 — npz 안의 값을 그대로 읽음).

사용법:
  python tools/browse_submission.py \
      --submission ../submission_15.npz \
      --pkl_dir ../data/test_public

조작:
  ← / →  : 이전/다음 scene
  q / Esc : 종료
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use('Agg')
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

import visualize_submission as vsub  # noqa: E402  (matplotlib.use('Agg')를 내부에서 다시 호출함)
import visualize_scenario as vs  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.patches as mpatches  # noqa: E402
plt.switch_backend('TkAgg')  # vsub/vs가 Agg로 고정해둔 걸 인터랙티브 백엔드로 되돌림

# 도로 타입 실제 의미 (data_preprocess.py의 _point_types 인덱스로 확정된 것) — 범례에 같이 표시.
ROAD_TYPE_LABELS = {
    'type_16_centerline':   'centerline',
    'type_2_dashed_white':  'dashed white',
    'type_3_dashed_yellow': 'dashed yellow',
    'type_8_solid_yellow':  'solid yellow',
    'type_9_solid_white':   'solid white',
    'type_12_edge':         'edge',
    'type_15_crosswalk':    'crosswalk',
}


def render_scene(ax, ds, arrays, scene, crop_radius):
    idx_map = render_scene._path_by_scene
    idx = idx_map[scene]
    _, calc_ids, d0, num_agents = vsub.prepare_scene(ds, idx)

    ids_key, traj_key = f'{scene}||ids', f'{scene}||traj'
    sub_ids = np.asarray(arrays[ids_key]).astype(np.int64)
    sub_traj = np.asarray(arrays[traj_key], dtype=np.float64)  # (M, 6, 80, 2)

    pred_full = np.zeros((num_agents, sub_traj.shape[1], vsub.NUM_FUTURE_STEPS, 2), dtype=np.float64)
    eval_mask = np.zeros(num_agents, dtype=bool)
    for row, aid in enumerate(sub_ids):
        if 0 <= aid < num_agents:
            pred_full[aid] = sub_traj[row]
            eval_mask[aid] = True

    agent = d0['agent']
    position = agent['position']
    av_index = agent['av_index']
    if hasattr(position, 'cpu'):
        position = position.cpu().numpy()
    if hasattr(av_index, 'item'):
        av_index = av_index.item()
    ego_pos = position[av_index, vsub.NUM_HIST - 1, :2]
    cx, cy = ego_pos[0], ego_pos[1]

    ax.clear()
    ax.set_facecolor('#F8FAFC')
    vs.draw_map(ax, d0, cx, cy, crop_radius)
    agent_metrics = vsub.draw_agents_multimode(ax, d0, pred_full, eval_mask)

    ax.set_xlim(cx - crop_radius, cx + crop_radius)
    ax.set_ylim(cy - crop_radius, cy + crop_radius)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.15, linewidth=0.5, color='#94A3B8')
    ax.tick_params(labelsize=7, colors='#64748B')

    # 원본(visualize_submission.py)과 동일한 에이전트/예측 범례.
    agent_legend = [
        mpatches.Patch(facecolor=vs.AGENT_COLORS[0], label='Vehicle'),
        mpatches.Patch(facecolor=vs.AGENT_COLORS[1], label='Pedestrian'),
        mpatches.Patch(facecolor=vs.AGENT_COLORS[2], label='Cyclist'),
        mpatches.Patch(facecolor=vs.EGO_COLOR, label='Ego'),
        plt.Line2D([0], [0], color='#64748B', linestyle='--', linewidth=1.2, label='GT Future'),
        plt.Line2D([0], [0], color=vs.PRED_COLOR, linewidth=2.0, label='Pred mode 0 (top-1)'),
        plt.Line2D([0], [0], color=vsub.ALT_MODE_COLOR, linewidth=0.9, alpha=0.6, label='Pred mode 1-5 (alt)'),
    ]
    leg1 = ax.legend(handles=agent_legend, loc='upper left', fontsize=9,
                     framealpha=0.9, edgecolor='#E2E8F0', title='Agent / Pred')
    ax.add_artist(leg1)

    # 도로 타입 범례 — 실제 의미(centerline/dashed/solid/edge/crosswalk)까지 같이 표시.
    road_legend = [mpatches.Patch(facecolor=vs.MAP_COLORS[k][0], label=v)
                   for k, v in ROAD_TYPE_LABELS.items()]
    ax.legend(handles=road_legend, loc='lower left', fontsize=8,
             framealpha=0.9, edgecolor='#E2E8F0', title='Road type')

    info = vs.parse_pkl_name(ds.raw_paths[idx])
    region_tag = info.get('region', 'na')
    n_pred = int(eval_mask.sum())
    title_parts = [scene, f'region={region_tag}', f'k=6 pred agents: {n_pred}']
    if agent_metrics:
        m1 = np.mean([v[0] for v in agent_metrics.values()])
        m6 = np.mean([v[1] for v in agent_metrics.values()])
        title_parts.append(f'minADE1={m1:.2f}m minADE6={m6:.2f}m')
    else:
        title_parts.append('no GT (test) - pred only')
    ax.set_title('  |  '.join(title_parts), fontsize=10, fontweight='bold', color='#1E293B')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--submission', nargs='+', required=True, help='submission.npz (shard 여러 개 가능)')
    ap.add_argument('--pkl_dir', required=True, help='제출 생성에 쓴 pkl 디렉토리 (예: data/test_public)')
    ap.add_argument('--scenes', nargs='*', default=None, help='특정 scene 키만 (미지정시 전체)')
    ap.add_argument('--region', type=str, default=None,
                    help='특정 지역만 필터링 (예: hanam, jeju, livinglab). scene 키가 "지역_..."로 '
                         '시작하는 걸 이용 — 대소문자 무시.')
    ap.add_argument('--crop_radius', type=float, default=60)
    args = ap.parse_args()

    arrays, scenes_all = vsub.load_submission(args.submission)
    print(f'제출물 로드: scene {len(scenes_all)}개')

    ds = vsub.build_dataset(args.pkl_dir)
    path_by_scene = {}
    for i, p in enumerate(ds.raw_paths):
        base = os.path.splitext(os.path.basename(p))[0]
        path_by_scene[base] = i
    print(f'pkl_dir 로드: {len(path_by_scene)}개 scene ({args.pkl_dir})')
    render_scene._path_by_scene = path_by_scene

    candidates = args.scenes if args.scenes else scenes_all
    if args.region:
        prefix = args.region.lower() + '_'
        candidates = [s for s in candidates if s.lower().startswith(prefix)]
        print(f'--region {args.region} 필터 적용: {len(candidates)}개 scene 후보')

    valid = []
    for scene in candidates:
        if scene not in path_by_scene:
            continue
        ids_key, traj_key = f'{scene}||ids', f'{scene}||traj'
        if ids_key not in arrays or traj_key not in arrays:
            continue
        if len(np.asarray(arrays[ids_key])) == 0:
            continue
        valid.append(scene)
    print(f'탐색 가능한 scene: {len(valid)}개 (평가 대상 agent 없거나 pkl 없는 건 자동 제외)')
    if not valid:
        print('표시할 scene이 없습니다.')
        return

    state = {'i': 0}
    fig, ax = plt.subplots(1, 1, figsize=(10, 10))

    def draw():
        render_scene(ax, ds, arrays, valid[state['i']], args.crop_radius)
        fig.canvas.draw_idle()

    def on_key(event):
        if event.key == 'right':
            state['i'] = min(len(valid) - 1, state['i'] + 1)
            draw()
        elif event.key == 'left':
            state['i'] = max(0, state['i'] - 1)
            draw()
        elif event.key in ('q', 'escape'):
            plt.close(fig)

    fig.canvas.mpl_connect('key_press_event', on_key)
    print(f"[{state['i']+1}/{len(valid)}] {valid[0]}")
    draw()
    plt.show()


if __name__ == '__main__':
    main()
