"""
제출물(submission.npz) 직접 시각화 스크립트
===============================================
tools/visualize_scenario.py 는 자체적으로 배치=1 단일 추론을 돌려 mode 하나만 그린다.
이 스크립트는 그와 달리 **재추론하지 않고 submission.npz 안의 값을 그대로 읽어** k=6 모드
전부를 그린다 — "실제로 무엇을 제출했는지"를 검증하는 용도.

mode 0(대표, 굵은 빨강) + mode 1~5(대안, 얇은 보라)를 한 이미지에 겹쳐 그려
예측의 불확실성(퍼짐 정도)을 함께 보여준다. GT 미래가 있는 pkl(val 등)이면 agent별
minADE_1/minADE_6 도 같이 표시하고, GT 가 없는 test_public 이면 예측만 그린다.

Usage:
    python tools/visualize_submission.py \
        --submission submission.npz \
        --pkl_dir data/test_public \
        --output_dir viz_submission \
        --n_samples 20

    # 특정 scene만 지정
    python tools/visualize_submission.py --submission submission.npz \
        --pkl_dir data/val_public --output_dir viz_submission \
        --scenes hanam_..._0000 jeju_..._0000
"""

import argparse
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
from matplotlib.collections import LineCollection
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
_EVAL = os.path.join(_ROOT, 'evaluation')
sys.path.insert(0, _HERE)
sys.path.insert(0, _EVAL)
sys.path.insert(0, _ROOT)

import visualize_scenario as vs  # noqa: E402  (map 그리기 · bbox · 라벨 유틸 재사용)
from generate_submission import build_dataset, prepare_scene  # noqa: E402
from challenge_rules import K_MODES, NUM_FUTURE_STEPS  # noqa: E402

ALT_MODE_COLOR = '#9333EA'  # mode 1~5 (보라, 대안 예측)
NUM_HIST = 11


# ═══════════════════════════════════════════════════════════════════
# 제출물 로드
# ═══════════════════════════════════════════════════════════════════

def load_submission(paths):
    """여러 shard npz 를 합쳐서 (arrays, scene 목록) 반환."""
    arrays, scenes = {}, []
    for p in paths:
        with np.load(p, allow_pickle=False) as z:
            for k in z.files:
                if k == '__scenes__':
                    scenes.extend(z[k].tolist())
                elif k == '__meta_json__':
                    continue
                else:
                    arrays[k] = z[k]
    if not scenes:
        scenes = sorted({k.split('||')[0] for k in arrays})
    return arrays, sorted(set(scenes))


# ═══════════════════════════════════════════════════════════════════
# agent 그리기 — history/bbox/GT 는 visualize_scenario.py 와 동일,
# 예측 부분만 6-모드로 확장
# ═══════════════════════════════════════════════════════════════════

def draw_agents_multimode(ax, data, pred_traj, eval_mask):
    """모든 agent 의 history/bbox/GT 미래 + eval 대상 agent 의 6-모드 예측을 그린다.

    pred_traj : (num_agents, 6, 80, 2) — eval 대상이 아닌 행은 0 으로 채워져 있어도 무방
                (eval_mask 로 그릴 대상만 선택하므로)
    eval_mask : (num_agents,) bool — submission.npz 의 ids 로 채워짐 (실제 제출 대상)
    """
    agent = data['agent']
    position = agent['position']
    heading = agent['heading']
    valid_mask = agent['valid_mask']
    agent_type = agent['type']
    av_index = agent['av_index']

    if hasattr(position, 'cpu'):
        position = position.cpu().numpy()
    if hasattr(heading, 'cpu'):
        heading = heading.cpu().numpy()
    if hasattr(valid_mask, 'cpu'):
        valid_mask = valid_mask.cpu().numpy()
    if hasattr(agent_type, 'cpu'):
        agent_type = agent_type.cpu().numpy()
    if hasattr(av_index, 'item'):
        av_index = av_index.item()

    num_agents = position.shape[0]
    agent_metrics = {}  # i -> (minADE1, minADE6)  (GT 있을 때만)

    for i in range(num_agents):
        is_ego = (i == av_index)
        atype = int(agent_type[i])
        color = vs.EGO_COLOR if is_ego else vs.AGENT_COLORS.get(atype, '#9CA3AF')

        # ── 히스토리 ──
        hist_valid = valid_mask[i, :NUM_HIST]
        hist_pos = position[i, :NUM_HIST, :2]
        hist_steps = np.where(hist_valid)[0]
        if len(hist_steps) >= 2:
            pts = hist_pos[hist_steps]
            ax.plot(pts[:, 0], pts[:, 1], color=color,
                    linewidth=2.5 if is_ego else 1.8,
                    solid_capstyle='round', zorder=10, alpha=0.9)

        # ── 현재 위치 bbox + heading ──
        if valid_mask[i, NUM_HIST - 1]:
            cx, cy = position[i, NUM_HIST - 1, 0], position[i, NUM_HIST - 1, 1]
            theta = heading[i, NUM_HIST - 1]
            bbox = vs.make_bbox_polygon(cx, cy, theta, atype)
            bbox.set_facecolor(color)
            bbox.set_edgecolor('white' if not is_ego else '#FFD700')
            bbox.set_linewidth(1.5 if is_ego else 0.8)
            bbox.set_alpha(0.85)
            bbox.set_zorder(15)
            ax.add_patch(bbox)
            arrow_len = 3.0 if atype == 0 else 1.5
            vs.draw_heading_arrow(ax, cx, cy, theta, arrow_len, color='white', lw=1.5, zorder=16)
            label_text = 'EGO' if is_ego else f'{vs.AGENT_NAMES[atype][0]}{i}'
            ax.text(cx, cy + 2.5, label_text,
                    fontsize=6.5 if is_ego else 5, ha='center', va='bottom',
                    color=color, fontweight='bold',
                    path_effects=[pe.withStroke(linewidth=2, foreground='white')],
                    zorder=25, clip_on=True)

        # ── GT future (있으면) ──
        future_valid = valid_mask[i, NUM_HIST:]
        future_pos = position[i, NUM_HIST:, :2]
        future_steps = np.where(future_valid)[0]
        if len(future_steps) >= 2:
            pts = future_pos[future_steps]
            ax.plot(pts[:, 0], pts[:, 1], color=color,
                    linewidth=1.2, linestyle='--', alpha=0.5,
                    zorder=8, dash_capstyle='round')
            ax.plot(pts[-1, 0], pts[-1, 1], 'o', color=color,
                    markersize=3, alpha=0.6, zorder=9)

        # ── 예측 6-모드 (eval 대상만) ──
        if not eval_mask[i]:
            continue
        modes = pred_traj[i]  # (6, 80, 2)

        # 대안 모드(1~5) 먼저 — 얇고 옅게, 뒤에 깔림
        for m in range(K_MODES - 1, 0, -1):
            pm = modes[m]
            pv = (np.abs(pm).sum(axis=-1) > 1e-3)
            steps = np.where(pv)[0]
            if len(steps) >= 2:
                pts = pm[steps]
                ax.plot(pts[:, 0], pts[:, 1], color=ALT_MODE_COLOR,
                        linewidth=0.9, alpha=0.35, zorder=11, solid_capstyle='round')

        # 대표 모드(0) — 굵고 진하게, 맨 위
        p0 = modes[0]
        p0v = (np.abs(p0).sum(axis=-1) > 1e-3)
        steps0 = np.where(p0v)[0]
        if len(steps0) >= 2:
            pts = p0[steps0]
            n_seg = len(pts) - 1
            segments = [[pts[s], pts[s + 1]] for s in range(n_seg)]
            alphas = np.linspace(0.9, 0.25, n_seg)
            colors = [(*matplotlib.colors.to_rgb(vs.PRED_COLOR), a) for a in alphas]
            lc = LineCollection(segments, colors=colors, linewidths=2.0,
                                zorder=13, capstyle='round')
            ax.add_collection(lc)
            ax.plot(pts[-1, 0], pts[-1, 1], 's', color=vs.PRED_COLOR,
                    markersize=4, alpha=0.9, zorder=14)

        # ── agent별 minADE1/minADE6 (GT future 있을 때만) ──
        if len(future_steps) > 0:
            common = np.intersect1d(future_steps, np.arange(modes.shape[1]))
            if len(common) > 0:
                ade_per_mode = [np.linalg.norm(modes[m, common] - future_pos[common], axis=-1).mean()
                                for m in range(modes.shape[0])]
                ade1, ade6 = ade_per_mode[0], min(ade_per_mode)
                agent_metrics[i] = (ade1, ade6)
                if valid_mask[i, NUM_HIST - 1]:
                    cx = position[i, NUM_HIST - 1, 0]
                    cy = position[i, NUM_HIST - 1, 1]
                    ade_color = '#16A34A' if ade6 < 2 else ('#EA580C' if ade6 < 10 else '#DC2626')
                    ax.text(cx, cy - 2.5, f'm0={ade1:.1f} min={ade6:.1f}m',
                            fontsize=4.3, ha='center', va='top',
                            color=ade_color, fontweight='bold',
                            path_effects=[pe.withStroke(linewidth=1.5, foreground='white')],
                            zorder=25, clip_on=True)

    return agent_metrics


# ═══════════════════════════════════════════════════════════════════
# 시나리오 1장 그리기
# ═══════════════════════════════════════════════════════════════════

def visualize_submission_scenario(data, scenario_id, pred_traj, eval_mask,
                                  output_path, crop_radius=60, corner_text=None):
    agent = data['agent']
    position = agent['position']
    av_index = agent['av_index']
    if hasattr(position, 'cpu'):
        position = position.cpu().numpy()
    if hasattr(av_index, 'item'):
        av_index = av_index.item()

    ego_pos = position[av_index, NUM_HIST - 1, :2]
    center_x, center_y = ego_pos[0], ego_pos[1]

    fig, ax = plt.subplots(1, 1, figsize=(16, 16), dpi=150)
    ax.set_facecolor('#F8FAFC')
    fig.patch.set_facecolor('#F8FAFC')

    vs.draw_map(ax, data, center_x, center_y, crop_radius)
    agent_metrics = draw_agents_multimode(ax, data, pred_traj, eval_mask)

    ax.set_xlim(center_x - crop_radius, center_x + crop_radius)
    ax.set_ylim(center_y - crop_radius, center_y + crop_radius)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.15, linewidth=0.5, color='#94A3B8')
    ax.tick_params(labelsize=7, colors='#64748B')

    legend_elements = [
        mpatches.Patch(facecolor=vs.AGENT_COLORS[0], label='Vehicle'),
        mpatches.Patch(facecolor=vs.AGENT_COLORS[1], label='Pedestrian'),
        mpatches.Patch(facecolor=vs.AGENT_COLORS[2], label='Cyclist'),
        mpatches.Patch(facecolor=vs.EGO_COLOR, label='Ego'),
        plt.Line2D([0], [0], color='#64748B', linestyle='--', linewidth=1.2, label='GT Future'),
        plt.Line2D([0], [0], color=vs.PRED_COLOR, linewidth=2.0, label='Pred mode 0 (top-1)'),
        plt.Line2D([0], [0], color=ALT_MODE_COLOR, linewidth=0.9, alpha=0.6, label='Pred mode 1-5 (alt)'),
    ]
    ax.legend(handles=legend_elements, loc='upper left', fontsize=13,
              framealpha=0.9, edgecolor='#E2E8F0', fancybox=True)

    n_pred = int(eval_mask.sum())
    title_parts = [f'Scenario: {scenario_id}', f'k=6 pred agents: {n_pred}']
    if agent_metrics:
        m1 = np.mean([v[0] for v in agent_metrics.values()])
        m6 = np.mean([v[1] for v in agent_metrics.values()])
        title_parts.append(f'mean minADE1={m1:.2f}m / minADE6={m6:.2f}m')
    else:
        title_parts.append('no GT (test) — pred only')
    ax.set_title('  |  '.join(title_parts), fontsize=10, fontweight='bold', color='#1E293B', pad=15)

    if corner_text:
        ax.text(0.985, 0.985, corner_text, transform=ax.transAxes,
                fontsize=13, ha='right', va='top', fontweight='bold',
                color='#0F172A', linespacing=1.5, zorder=40,
                bbox=dict(boxstyle='round,pad=0.5', facecolor='white',
                          edgecolor='#334155', linewidth=1.2, alpha=0.9))

    scale_x = center_x - crop_radius + 10
    scale_y = center_y - crop_radius + 8
    ax.plot([scale_x, scale_x + 20], [scale_y, scale_y], color='#1E293B', linewidth=2, zorder=30)
    ax.text(scale_x + 10, scale_y + 2, '20m', fontsize=7, ha='center', color='#1E293B',
            zorder=30, clip_on=True)

    ax.set_clip_on(True)
    plt.tight_layout()
    fig.savefig(output_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    return output_path, agent_metrics


# ═══════════════════════════════════════════════════════════════════
# 메인
# ═══════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(description='submission.npz 의 k=6 예측을 직접 시각화 (재추론 없음)')
    ap.add_argument('--submission', nargs='+', required=True, help='submission.npz (shard 여러 개 가능)')
    ap.add_argument('--pkl_dir', required=True,
                    help='제출 생성에 사용한 pkl 디렉토리 (예: data/test_public, data/val_public)')
    ap.add_argument('--output_dir', default='viz_submission')
    ap.add_argument('--scenes', nargs='*', default=None, help='특정 scene 키만 지정 (미지정시 전체 순회)')
    ap.add_argument('--n_samples', type=int, default=20)
    ap.add_argument('--crop_radius', type=float, default=60)
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--num_shards', type=int, default=1)
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    arrays, scenes_all = load_submission(args.submission)
    print(f'제출물 로드: scene {len(scenes_all)}개')

    target_scenes = args.scenes if args.scenes else scenes_all

    ds = build_dataset(args.pkl_dir)
    path_by_scene = {}
    for i, p in enumerate(ds.raw_paths):
        base = os.path.splitext(os.path.basename(p))[0]
        path_by_scene[base] = i
    print(f'pkl_dir 로드: {len(path_by_scene)}개 scene ({args.pkl_dir})')

    count = 0
    for si, scene in enumerate(target_scenes):
        if count >= args.n_samples:
            break
        if args.num_shards > 1 and (si % args.num_shards != args.shard):
            continue
        if scene not in path_by_scene:
            print(f'  [skip] {scene}: --pkl_dir 에서 해당 pkl을 찾을 수 없음')
            continue
        ids_key, traj_key = f'{scene}||ids', f'{scene}||traj'
        if ids_key not in arrays or traj_key not in arrays:
            print(f'  [skip] {scene}: submission.npz 에 없음')
            continue

        sub_ids = np.asarray(arrays[ids_key]).astype(np.int64)
        sub_traj = np.asarray(arrays[traj_key], dtype=np.float64)  # (M, 6, 80, 2)
        if len(sub_ids) == 0:
            print(f'  [skip] {scene}: 평가 대상 agent 0명')
            continue

        idx = path_by_scene[scene]
        _, calc_ids, d0, num_agents = prepare_scene(ds, idx)
        if len(calc_ids) and set(calc_ids.tolist()) != set(sub_ids.tolist()):
            print(f'  [warn] {scene}: eval_agent_indices() 재계산 결과가 npz ids와 다름 '
                  f'— --pkl_dir 이 제출 생성 시점과 다른 pkl 일 수 있음')

        pred_full = np.zeros((num_agents, sub_traj.shape[1], NUM_FUTURE_STEPS, 2), dtype=np.float64)
        eval_mask = np.zeros(num_agents, dtype=bool)
        for row, aid in enumerate(sub_ids):
            if 0 <= aid < num_agents:
                pred_full[aid] = sub_traj[row]
                eval_mask[aid] = True

        info = vs.parse_pkl_name(ds.raw_paths[idx])
        corner_text = vs.make_corner_text(info)
        region_tag = info.get('region', 'na')
        out_path = os.path.join(args.output_dir, f'{count:05d}_{region_tag}_{scene}.png')

        _, metrics = visualize_submission_scenario(
            d0, scene, pred_full, eval_mask, out_path,
            crop_radius=args.crop_radius, corner_text=corner_text)

        if metrics:
            m1 = np.mean([v[0] for v in metrics.values()])
            m6 = np.mean([v[1] for v in metrics.values()])
            print(f'  [{count}] {scene}: agents={eval_mask.sum()}, '
                  f'minADE1={m1:.2f}m minADE6={m6:.2f}m — {out_path}')
        else:
            print(f'  [{count}] {scene}: agents={eval_mask.sum()}, GT 없음(test) — {out_path}')
        count += 1

    print(f'\n완료: {count}장 -> {args.output_dir}/')


if __name__ == '__main__':
    main()
