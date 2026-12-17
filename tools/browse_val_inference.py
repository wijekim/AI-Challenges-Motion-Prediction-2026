"""
체크포인트로 val 데이터를 실제로 추론(k=6 롤아웃)해서, GT와 겹쳐서 바로 보는
인터랙티브 뷰어. submission.npz를 미리 만들 필요 없음 — 씬을 넘길 때마다
그 자리에서 inference() 호출. 렌더링은 browse_submission.py/visualize_submission.py와
동일 로직(draw_agents_multimode) 재사용. 파일 저장 없음.

사용법:
  python tools/browse_val_inference.py --ckpt checkpoints/baseline.ckpt --limit 200
  # minADE 나쁜 순서로 정렬해서 보고 싶으면:
  python tools/browse_val_inference.py --ckpt cat_k_run/epoch=00.ckpt --limit 200 --sort_worst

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
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, 'evaluation'))

import generate_submission as gs  # noqa: E402
import visualize_submission as vsub  # noqa: E402
import visualize_scenario as vs  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.patches as mpatches  # noqa: E402
plt.switch_backend('TkAgg')

ROAD_TYPE_LABELS = {
    'type_16_centerline':   'centerline',
    'type_2_dashed_white':  'dashed white',
    'type_3_dashed_yellow': 'dashed yellow',
    'type_8_solid_yellow':  'solid yellow',
    'type_9_solid_white':   'solid white',
}


def run_inference(model, ds, idx, device, seed):
    scene, ids, d0, num_agents = gs.prepare_scene(ds, idx)
    if len(ids) == 0:
        return scene, None, None, d0
    try:
        batch = gs.make_batch(d0, 6, device)
        traj = gs.infer_batch(model, batch, num_agents, 6, seed + idx)
    except RuntimeError as e:
        if 'out of memory' not in str(e).lower():
            raise
        torch.cuda.empty_cache()
        traj = gs.infer_sequential(model, d0, num_agents, 6, seed + idx, device)
    traj = traj.cpu().numpy().astype(np.float64)  # (A, 6, 80, 2)

    pred_full = np.zeros((num_agents, 6, vsub.NUM_FUTURE_STEPS, 2), dtype=np.float64)
    eval_mask = np.zeros(num_agents, dtype=bool)
    for aid in ids:
        aid = int(aid)
        pred_full[aid] = traj[aid]
        eval_mask[aid] = True
    return scene, pred_full, eval_mask, d0


def render_scene(ax, d0, pred_full, eval_mask, scenario_id, crop_radius, extra_tag):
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

    road_legend = [mpatches.Patch(facecolor=vs.MAP_COLORS[k][0], label=v)
                   for k, v in ROAD_TYPE_LABELS.items()]
    ax.legend(handles=road_legend, loc='lower left', fontsize=8,
             framealpha=0.9, edgecolor='#E2E8F0', title='Road type')

    n_pred = int(eval_mask.sum())
    title_parts = [scenario_id, f'k=6 pred agents: {n_pred}']
    if agent_metrics:
        m1 = np.mean([v[0] for v in agent_metrics.values()])
        m6 = np.mean([v[1] for v in agent_metrics.values()])
        title_parts.append(f'minADE1={m1:.2f}m minADE6={m6:.2f}m')
    else:
        title_parts.append('예측 대상 없음')
    if extra_tag:
        title_parts.append(extra_tag)
    ax.set_title('  |  '.join(title_parts), fontsize=10, fontweight='bold', color='#1E293B')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default=os.path.join(_ROOT, 'configs/validation/val_make.yaml'))
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--data_dir', default=os.path.join(_ROOT, 'data/processed/val_new'))
    ap.add_argument('--limit', type=int, default=200, help='몇 개 씬을 훑을지(0=전체)')
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--crop_radius', type=float, default=60)
    ap.add_argument('--sort_worst', action='store_true',
                    help='켜면 --limit개를 미리 다 추론해서 minADE1 나쁜 순서로 정렬(느림)')
    args = ap.parse_args()

    model = gs.build_model(args.config, args.ckpt, args.device)
    ds = gs.build_dataset(args.data_dir)
    n = len(ds) if args.limit == 0 else min(len(ds), args.limit)
    print(f'ckpt={args.ckpt}  scenes={n} (of {len(ds)})')

    order = list(range(n))
    cache = {}
    if args.sort_worst:
        print('minADE1 계산 중(정렬용)...')
        scored = []
        for idx in order:
            scene, pred_full, eval_mask, d0 = run_inference(model, ds, idx, args.device, args.seed)
            cache[idx] = (scene, pred_full, eval_mask, d0)
            if pred_full is None:
                scored.append((idx, -1.0))
                continue
            m = vsub.draw_agents_multimode(plt.gca(), d0, pred_full, eval_mask)
            m1 = np.mean([v[0] for v in m.values()]) if m else -1.0
            scored.append((idx, m1))
            if (len(scored)) % 50 == 0:
                print(f'  [{len(scored)}/{n}]')
        plt.close('all')
        scored.sort(key=lambda x: -x[1])
        order = [idx for idx, _ in scored]
        print('정렬 완료 (minADE1 나쁜 순)')

    state = {'i': 0}
    fig, ax = plt.subplots(1, 1, figsize=(10, 10))

    def load_and_draw():
        idx = order[state['i']]
        if idx in cache:
            scene, pred_full, eval_mask, d0 = cache[idx]
        else:
            scene, pred_full, eval_mask, d0 = run_inference(model, ds, idx, args.device, args.seed)
            cache[idx] = (scene, pred_full, eval_mask, d0)
        if pred_full is None:
            print(f"[{state['i']+1}/{n}] {scene} — 예측 대상(eval target) 없음, 스킵")
            return
        rank_tag = f'rank {state["i"]+1}/{n}' if args.sort_worst else None
        render_scene(ax, d0, pred_full, eval_mask, scene, args.crop_radius, rank_tag)
        fig.canvas.draw_idle()
        print(f"[{state['i']+1}/{n}] idx={idx} {scene}")

    def on_key(event):
        if event.key == 'right':
            state['i'] = min(n - 1, state['i'] + 1)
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
