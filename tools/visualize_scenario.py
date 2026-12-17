"""
시나리오 시각화 스크립트
===============================
각 pkl에 대해 맵, 히스토리, GT future, pred future를 한 장의 이미지로 시각화.

Usage:
    # inference 포함 (checkpoint 필요)
    python tools/visualize_scenario.py \
        --config configs/validation/validation_baseline_official_val.yaml \
        --ckpt checkpoints/baseline.ckpt \
        --output_dir viz_output \
        --n_samples 20

    # GT만 (checkpoint 불필요)
    python tools/visualize_scenario.py \
        --config configs/validation/validation_baseline_official_val.yaml \
        --output_dir viz_output \
        --gt_only \
        --n_samples 20
"""

import argparse
import math
import os
import re
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, Polygon
from matplotlib.collections import LineCollection, PatchCollection
import matplotlib.patheffects as pe
import numpy as np
import torch

sys.path.insert(0, '.')
from smart.model import SMART
from smart.transforms import WaymoTargetBuilder
from smart.datasets.scalable_dataset import MultiDataset
from smart.utils.config import load_config_act
from smart.utils.log import Logging
from torch_geometric.loader import DataLoader


# ═══════════════════════════════════════════════════════════════════
# 색상 팔레트 & 스타일
# ═══════════════════════════════════════════════════════════════════

# 에이전트 타입별 색상
AGENT_COLORS = {
    0: '#2563EB',  # vehicle — blue
    1: '#16A34A',  # pedestrian — green
    2: '#EA580C',  # cyclist — orange
    3: '#9CA3AF',  # background — gray
}
AGENT_NAMES = {0: 'Vehicle', 1: 'Pedestrian', 2: 'Cyclist', 3: 'Background'}
EGO_COLOR = '#1E1E1E'
PRED_COLOR = '#DC2626'  # red

# 맵 포인트 타입별 색상 — 원본 type 번호 그대로 카테고리로 씀(색상, alpha, linewidth).
# 실제 데이터에 나타나는 타입은 {2,3,8,9,12,15,16} 7종류뿐이라(train_new 샘플로 확인).
# 의미는 data_preprocess.py의 _point_types 리스트(인덱스가 곧 map_point.type 값)로 확정:
#   _point_types = ['DASH_SOLID_YELLOW'(0), 'DASH_SOLID_WHITE'(1), 'DASHED_WHITE'(2),
#     'DASHED_YELLOW'(3), 'DOUBLE_SOLID_YELLOW'(4), 'DOUBLE_SOLID_WHITE'(5),
#     'DOUBLE_DASH_YELLOW'(6), 'DOUBLE_DASH_WHITE'(7), 'SOLID_YELLOW'(8), 'SOLID_WHITE'(9),
#     'SOLID_DASH_WHITE'(10), 'SOLID_DASH_YELLOW'(11), 'EDGE'(12), 'NONE'(13),
#     'UNKNOWN'(14), 'CROSSWALK'(15), 'CENTERLINE'(16)]
MAP_COLORS = {
    'type_16_centerline':    ('#94A3B8', 0.4, 0.8),   # 회색 — 차선 중심선(가상의 주행경로, 실제 도색 아님)
    'type_2_dashed_white':   ('#3B82F6', 0.5, 0.6),   # 파랑 — 흰색 점선(차선 구분선)
    'type_3_dashed_yellow':  ('#22C55E', 0.5, 0.6),   # 초록 — 노란색 점선(중앙선류, 추월 가능)
    'type_8_solid_yellow':   ('#A855F7', 0.5, 0.6),   # 보라 — 노란색 실선(중앙선류, 추월 금지)
    'type_9_solid_white':    ('#EC4899', 0.5, 0.6),   # 분홍 — 흰색 실선(차선 경계, 변경 자제)
    'type_12_edge':          ('#64748B', 0.6, 1.0),   # 진회색 — 도로 가장자리(경계, 도색선 아님)
    'type_15_crosswalk':     ('#FBBF24', 0.3, 1.2),   # 노랑 — 횡단보도
    'other':                 ('#E2E8F0', 0.3, 0.4),   # 연회색 (위 7종 외 미확인 타입 전부)
}

# 포인트 타입(원본 번호) → 카테고리. 새 타입이 데이터에 나타나면 'other'로 빠지니
# 위 MAP_COLORS/draw_order에 항목을 추가해주면 됨.
_TYPE_TO_CATEGORY = {
    16: 'type_16_centerline',
    15: 'type_15_crosswalk',
    12: 'type_12_edge',
    2: 'type_2_dashed_white',
    3: 'type_3_dashed_yellow',
    8: 'type_8_solid_yellow',
    9: 'type_9_solid_white',
}


def point_type_category(pt_type):
    return _TYPE_TO_CATEGORY.get(int(pt_type), 'other')


# ═══════════════════════════════════════════════════════════════════
# 바운딩 박스 그리기
# ═══════════════════════════════════════════════════════════════════

BBOX_SIZE = {0: (2.0, 4.8), 1: (0.8, 0.8), 2: (0.8, 2.0), 3: (1.0, 1.0)}

def make_bbox_polygon(x, y, theta, agent_type):
    """에이전트 바운딩 박스 Polygon 반환"""
    w, l = BBOX_SIZE.get(int(agent_type), (1.0, 1.0))
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    corners = []
    for dx, dy in [(0.5*l, 0.5*w), (0.5*l, -0.5*w),
                    (-0.5*l, -0.5*w), (-0.5*l, 0.5*w)]:
        rx = x + dx * cos_t - dy * sin_t
        ry = y + dx * sin_t + dy * cos_t
        corners.append((rx, ry))
    return Polygon(corners, closed=True)


def draw_heading_arrow(ax, x, y, theta, length, color, lw=1.5, zorder=20):
    """heading 방향 화살표"""
    dx = length * math.cos(theta)
    dy = length * math.sin(theta)
    ax.annotate('', xy=(x + dx, y + dy), xytext=(x, y),
                arrowprops=dict(arrowstyle='->', color=color, lw=lw),
                zorder=zorder, clip_on=True)


# ═══════════════════════════════════════════════════════════════════
# 맵 그리기
# ═══════════════════════════════════════════════════════════════════

def _merge_segments(segments, tol=0.5):
    """끝점이 가까운 세그먼트들을 연결하여 긴 polyline으로 병합.

    각 세그먼트의 endpoint(시작/끝) 간 거리가 tol 이내이면 이어 붙인다.
    """
    if not segments:
        return []

    # 사용 가능한 세그먼트 풀 (index → pts)
    remaining = {i: seg for i, seg in enumerate(segments)}
    merged = []

    while remaining:
        # 아무 세그먼트에서 시작
        start_idx = next(iter(remaining))
        chain = remaining.pop(start_idx)

        changed = True
        while changed:
            changed = False
            for idx in list(remaining):
                seg = remaining[idx]
                # chain 끝 ↔ seg 시작
                if np.linalg.norm(chain[-1] - seg[0]) < tol:
                    chain = np.vstack([chain, seg[1:]])
                    remaining.pop(idx)
                    changed = True
                # chain 끝 ↔ seg 끝 (seg를 뒤집어서 연결)
                elif np.linalg.norm(chain[-1] - seg[-1]) < tol:
                    chain = np.vstack([chain, seg[-2::-1]])
                    remaining.pop(idx)
                    changed = True
                # seg 끝 ↔ chain 시작
                elif np.linalg.norm(seg[-1] - chain[0]) < tol:
                    chain = np.vstack([seg[:-1], chain])
                    remaining.pop(idx)
                    changed = True
                # seg 시작 ↔ chain 시작 (seg 뒤집어서 앞에 연결)
                elif np.linalg.norm(seg[0] - chain[0]) < tol:
                    chain = np.vstack([seg[::-1][:-1], chain])
                    remaining.pop(idx)
                    changed = True

        merged.append(chain)

    return merged


def draw_map(ax, data, center_x, center_y, radius):
    """맵 polyline을 타입별로 그리기 (인접 세그먼트 병합)"""
    if 'map_point' not in getattr(data, 'node_types', []):
        return

    pt_pos = data['map_point']['position']
    pt_type = data['map_point']['type']
    edge_index = data[('map_point', 'to', 'map_polygon')]['edge_index']

    if isinstance(pt_pos, torch.Tensor):
        pt_pos = pt_pos.cpu().numpy()
    if isinstance(pt_type, torch.Tensor):
        pt_type = pt_type.cpu().numpy()
    if isinstance(edge_index, torch.Tensor):
        edge_index = edge_index.cpu().numpy()

    # polygon별로 polyline 수집
    segments_by_cat = {k: [] for k in MAP_COLORS}

    for poly_idx in np.unique(edge_index[1]):
        mask = edge_index[1] == poly_idx
        pt_indices = edge_index[0, mask]
        pts = pt_pos[pt_indices, :2]

        if len(pts) < 2:
            continue

        # 뷰포트 밖이면 스킵 (약간 여유를 두어 경계 세그먼트도 포함)
        margin = 20
        if (pts[:, 0].max() < center_x - radius - margin or
            pts[:, 0].min() > center_x + radius + margin or
            pts[:, 1].max() < center_y - radius - margin or
            pts[:, 1].min() > center_y + radius + margin):
            continue

        cat = point_type_category(int(pt_type[pt_indices[0]]))
        segments_by_cat[cat].append(pts)

    # 카테고리별로 인접 세그먼트 병합
    merged_by_cat = {}
    for cat, segs in segments_by_cat.items():
        merged_by_cat[cat] = _merge_segments(segs) if segs else []

    # 뒤에서 앞으로 그리기 (centerline → lane → edge → crosswalk)
    draw_order = ['other', 'type_16_centerline', 'type_2_dashed_white', 'type_3_dashed_yellow',
                  'type_8_solid_yellow', 'type_9_solid_white', 'type_12_edge', 'type_15_crosswalk']
    for cat in draw_order:
        if not merged_by_cat[cat]:
            continue
        color, alpha, lw = MAP_COLORS[cat]
        for pts in merged_by_cat[cat]:
            ax.plot(pts[:, 0], pts[:, 1], color=color, alpha=alpha,
                    linewidth=lw, solid_capstyle='round', zorder=1)


# ═══════════════════════════════════════════════════════════════════
# 에이전트 그리기
# ═══════════════════════════════════════════════════════════════════

def draw_agents(ax, data, pred_traj=None, eval_mask_cat3=None):
    """모든 에이전트의 히스토리, GT future, pred future 그리기"""
    agent = data['agent']
    position = agent['position']
    heading = agent['heading']
    valid_mask = agent['valid_mask']
    agent_type = agent['type']
    category = agent['category']
    av_index = agent['av_index']

    if isinstance(position, torch.Tensor):
        position = position.cpu().numpy()
    if isinstance(heading, torch.Tensor):
        heading = heading.cpu().numpy()
    if isinstance(valid_mask, torch.Tensor):
        valid_mask = valid_mask.cpu().numpy()
    if isinstance(agent_type, torch.Tensor):
        agent_type = agent_type.cpu().numpy()
    if isinstance(category, torch.Tensor):
        category = category.cpu().numpy()
    if isinstance(av_index, torch.Tensor):
        av_index = av_index.item()
    if pred_traj is not None and isinstance(pred_traj, torch.Tensor):
        pred_traj = pred_traj.cpu().numpy()
    if eval_mask_cat3 is not None and isinstance(eval_mask_cat3, torch.Tensor):
        eval_mask_cat3 = eval_mask_cat3.cpu().numpy()

    num_agents = position.shape[0]
    num_hist = 11

    agent_ade = {}  # agent_idx → ADE

    for i in range(num_agents):
        is_ego = (i == av_index)
        atype = int(agent_type[i])
        cat = int(category[i])
        color = EGO_COLOR if is_ego else AGENT_COLORS.get(atype, '#9CA3AF')

        # 히스토리 (step 1~10, step 0은 vector_repr에서 invalid)
        hist_valid = valid_mask[i, :num_hist]
        hist_pos = position[i, :num_hist, :2]
        hist_steps = np.where(hist_valid)[0]

        if len(hist_steps) >= 2:
            pts = hist_pos[hist_steps]
            ax.plot(pts[:, 0], pts[:, 1], color=color,
                    linewidth=2.5 if is_ego else 1.8,
                    solid_capstyle='round', zorder=10,
                    alpha=0.9)

        # 현재 위치 (step 10) — 바운딩 박스 + heading
        if valid_mask[i, num_hist - 1]:
            cx, cy = position[i, num_hist - 1, 0], position[i, num_hist - 1, 1]
            theta = heading[i, num_hist - 1]

            bbox = make_bbox_polygon(cx, cy, theta, atype)
            bbox.set_facecolor(color)
            bbox.set_edgecolor('white' if not is_ego else '#FFD700')
            bbox.set_linewidth(1.5 if is_ego else 0.8)
            bbox.set_alpha(0.85)
            bbox.set_zorder(15)
            ax.add_patch(bbox)

            # heading 화살표
            arrow_len = 3.0 if atype == 0 else 1.5
            draw_heading_arrow(ax, cx, cy, theta, arrow_len, color='white', lw=1.5, zorder=16)

            # 에이전트 라벨
            label_text = 'EGO' if is_ego else f'{AGENT_NAMES[atype][0]}{i}'
            fontsize = 6.5 if is_ego else 5
            ax.text(cx, cy + 2.5, label_text,
                    fontsize=fontsize, ha='center', va='bottom',
                    color=color, fontweight='bold',
                    path_effects=[pe.withStroke(linewidth=2, foreground='white')],
                    zorder=25, clip_on=True)

        # GT future (step 11~90)
        future_valid = valid_mask[i, num_hist:]
        future_pos = position[i, num_hist:, :2]
        future_steps = np.where(future_valid)[0]

        if len(future_steps) >= 2:
            pts = future_pos[future_steps]
            ax.plot(pts[:, 0], pts[:, 1], color=color,
                    linewidth=1.2, linestyle='--', alpha=0.5,
                    zorder=8, dash_capstyle='round')
            # endpoint 마커
            ax.plot(pts[-1, 0], pts[-1, 1], 'o', color=color,
                    markersize=3, alpha=0.6, zorder=9)

        # Pred future (빨간색)
        if (pred_traj is not None and eval_mask_cat3 is not None
                and eval_mask_cat3[i]):
            pred_i = pred_traj[i]  # (80, 2)
            # 유효한 프레임만 (0이 아닌)
            pred_valid = (np.abs(pred_i).sum(axis=-1) > 1e-3)
            pred_steps = np.where(pred_valid)[0]

            if len(pred_steps) >= 2:
                pts = pred_i[pred_steps]
                # 그라데이션 alpha: 가까운 미래 0.4 → 먼 미래 0.05
                n_seg = len(pts) - 1
                segments = [[pts[s], pts[s + 1]] for s in range(n_seg)]
                alphas = np.linspace(0.4, 0.05, n_seg)
                colors = [(*matplotlib.colors.to_rgb(PRED_COLOR), a) for a in alphas]
                lc = LineCollection(segments, colors=colors,
                                    linewidths=1.5, zorder=12,
                                    capstyle='round')
                ax.add_collection(lc)
                ax.plot(pts[-1, 0], pts[-1, 1], 's', color=PRED_COLOR,
                        markersize=3, alpha=0.2, zorder=13)

            # per-agent ADE
            if len(future_steps) > 0:
                common_steps = np.intersect1d(future_steps,
                                               np.arange(pred_i.shape[0]))
                if len(common_steps) > 0:
                    ade = np.linalg.norm(
                        pred_i[common_steps] - future_pos[common_steps],
                        axis=-1).mean()
                    agent_ade[i] = ade

                    # ADE 표시
                    if valid_mask[i, num_hist - 1]:
                        cx = position[i, num_hist - 1, 0]
                        cy = position[i, num_hist - 1, 1]
                        ade_color = '#16A34A' if ade < 2 else (
                            '#EA580C' if ade < 10 else '#DC2626')
                        ax.text(cx, cy - 2.5,
                                f'{ade:.1f}m',
                                fontsize=4.5, ha='center', va='top',
                                color=ade_color, fontweight='bold',
                                path_effects=[pe.withStroke(linewidth=1.5,
                                                            foreground='white')],
                                zorder=25, clip_on=True)

    return agent_ade


# ═══════════════════════════════════════════════════════════════════
# 메인 시각화 함수
# ═══════════════════════════════════════════════════════════════════

# matplotlib 기본 폰트가 한글 미지원(□□) → 영문 표기 사용
REGION_DISP = {'hanam': 'HANAM', 'jeju': 'JEJU', 'livinglab': 'LIVINGLAB'}


def parse_pkl_name(path):
    """전처리 pkl 파일명에서 지역/로그세션/오프셋/차량/위치코드 파싱.
    예: jeju_2025-02-20__2025-02-20-10-32-30_105s_v5_JEJU0_0000.pkl
    """
    base = os.path.basename(path)
    base = re.sub(r'\.pkl$', '', base)
    region = base.split('_')[0]
    orig = base.split('__', 1)[1] if '__' in base else base
    orig = re.sub(r'_\d{4}$', '', orig)          # 끝의 _0000 record index 제거
    parts = orig.split('_')
    session = parts[0] if parts else orig          # YYYY-MM-DD-HH-MM-SS
    rest = parts[1:]
    offset = next((p for p in rest if re.fullmatch(r'\d+s', p)), '')
    vehicle = next((p for p in rest if re.fullmatch(r'v\d+', p)), '')
    loc = rest[-1] if rest else ''
    return dict(region=region, session=session, offset=offset,
                vehicle=vehicle, loc=loc)


def make_corner_text(info):
    """우상단에 표시할 지역·로그 정보 문자열 구성"""
    region = info.get('region', '')
    region_disp = REGION_DISP.get(region, region.upper())
    lines = [region_disp]
    if info.get('session'):
        lines.append(info['session'])
    third = []
    if info.get('loc'):
        third.append(info['loc'])
    if info.get('vehicle'):
        third.append(info['vehicle'])
    if info.get('offset'):
        third.append(f"+{info['offset']}")
    if third:
        lines.append('  ·  '.join(third))
    return '\n'.join(lines)


def visualize_scenario(data, scenario_id, pred_traj=None,
                       eval_mask_cat3=None, output_path=None,
                       crop_radius=120, corner_text=None):
    """단일 시나리오를 한 장의 이미지로 시각화"""
    agent = data['agent']
    position = agent['position']
    av_index = agent['av_index']

    if isinstance(position, torch.Tensor):
        position = position.cpu().numpy()
    if isinstance(av_index, torch.Tensor):
        av_index = av_index.item()

    # ego 위치 기준 크롭
    ego_pos = position[av_index, 10, :2]
    center_x, center_y = ego_pos[0], ego_pos[1]

    # ── Figure 생성 ──
    fig, ax = plt.subplots(1, 1, figsize=(16, 16), dpi=150)
    ax.set_facecolor('#F8FAFC')
    fig.patch.set_facecolor('#F8FAFC')

    # 맵 그리기
    draw_map(ax, data, center_x, center_y, crop_radius)

    # 에이전트 그리기
    agent_ade = draw_agents(ax, data, pred_traj, eval_mask_cat3)

    # ── 축 설정 ──
    ax.set_xlim(center_x - crop_radius, center_x + crop_radius)
    ax.set_ylim(center_y - crop_radius, center_y + crop_radius)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.15, linewidth=0.5, color='#94A3B8')
    ax.tick_params(labelsize=7, colors='#64748B')

    # ── 범례 ──
    legend_elements = [
        mpatches.Patch(facecolor=AGENT_COLORS[0], label='Vehicle'),
        mpatches.Patch(facecolor=AGENT_COLORS[1], label='Pedestrian'),
        mpatches.Patch(facecolor=AGENT_COLORS[2], label='Cyclist'),
        mpatches.Patch(facecolor=EGO_COLOR, label='Ego'),
        plt.Line2D([0], [0], color='#64748B', linestyle='--',
                    linewidth=1.2, label='GT Future'),
        plt.Line2D([0], [0], color=PRED_COLOR, linewidth=1.5,
                    label='Predicted'),
    ]
    ax.legend(handles=legend_elements, loc='upper left',
              fontsize=14, framealpha=0.9, edgecolor='#E2E8F0',
              fancybox=True)

    # ── 타이틀 ──
    agent_type = agent['type']
    category = agent['category']
    if isinstance(agent_type, torch.Tensor):
        agent_type = agent_type.cpu().numpy()
    if isinstance(category, torch.Tensor):
        category = category.cpu().numpy()

    n_agents = len(agent_type)
    n_veh = (agent_type == 0).sum()
    n_ped = (agent_type == 1).sum()
    n_cyc = (agent_type == 2).sum()
    n_pred = (category == 3).sum()

    title_parts = [
        f'Scenario: {scenario_id}',
        f'Agents: {n_agents} (V:{n_veh} P:{n_ped} C:{n_cyc})',
        f'Predicted: {n_pred}',
    ]

    if agent_ade:
        ade_vals = list(agent_ade.values())
        mean_ade = np.mean(ade_vals)
        median_ade = np.median(ade_vals)
        title_parts.append(f'ADE: mean={mean_ade:.2f}m, median={median_ade:.2f}m')

    ax.set_title('  |  '.join(title_parts),
                  fontsize=10, fontweight='bold', color='#1E293B',
                  pad=15)

    # ── 우상단 지역/로그 표시 ──
    if corner_text:
        ax.text(0.985, 0.985, corner_text, transform=ax.transAxes,
                fontsize=13, ha='right', va='top', fontweight='bold',
                color='#0F172A', linespacing=1.5, zorder=40,
                bbox=dict(boxstyle='round,pad=0.5', facecolor='white',
                          edgecolor='#334155', linewidth=1.2, alpha=0.9))

    # ── 스케일 바 ──
    scale_x = center_x - crop_radius + 10
    scale_y = center_y - crop_radius + 8
    ax.plot([scale_x, scale_x + 20], [scale_y, scale_y],
            color='#1E293B', linewidth=2, zorder=30)
    ax.text(scale_x + 10, scale_y + 2, '20m',
            fontsize=7, ha='center', color='#1E293B', zorder=30,
            clip_on=True)

    # ── 저장 ──
    ax.set_clip_on(True)
    plt.tight_layout()
    if output_path:
        fig.savefig(output_path, facecolor=fig.get_facecolor())
        plt.close(fig)
        return output_path
    else:
        plt.show()
        return None


# ═══════════════════════════════════════════════════════════════════
# 메인
# ═══════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description='시나리오 시각화')
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--ckpt', type=str, default='')
    parser.add_argument('--output_dir', type=str, default='viz_output')
    parser.add_argument('--n_samples', type=int, default=10)
    parser.add_argument('--gt_only', action='store_true',
                        help='GT만 시각화 (inference 없이)')
    parser.add_argument('--crop_radius', type=float, default=60,
                        help='ego 중심 크롭 반경 (m)')
    parser.add_argument('--shard', type=int, default=0,
                        help='이 프로세스가 처리할 샤드 인덱스')
    parser.add_argument('--num_shards', type=int, default=1,
                        help='전체 샤드 수 (idx %% num_shards == shard 만 처리)')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    config = load_config_act(args.config)

    # 모델 로드
    model = None
    if not args.gt_only and args.ckpt:
        model = SMART(config.Model)
        logger = Logging().log(level='DEBUG')
        model.load_params_from_file(filename=args.ckpt, logger=logger)
        model.inference_token = True
        model.eval()
        model = model.cuda()
        print(f"모델 로드 완료: {args.ckpt}")

    # 데이터 로드
    val_dataset = MultiDataset(
        root=None, split='val',
        raw_dir=config.Dataset.val_raw_dir,
        processed_dir=config.Dataset.val_processed_dir,
        transform=WaymoTargetBuilder(11, 80))
    loader = DataLoader(val_dataset, batch_size=1, shuffle=False)
    print(f"데이터셋: {len(val_dataset)} 시나리오")

    count = 0
    with torch.no_grad():
        for i, data in enumerate(loader):
            if i >= args.n_samples:
                break
            if args.num_shards > 1 and (i % args.num_shards != args.shard):
                continue

            scenario_id = data.get('scenario_id', [f'scenario_{i}'])
            if isinstance(scenario_id, list):
                scenario_id = scenario_id[0]

            # pkl 파일명에서 지역/로그 파싱 → 우상단 표시
            try:
                info = parse_pkl_name(val_dataset.raw_paths[i])
                corner_text = make_corner_text(info)
            except Exception:
                info, corner_text = {}, None

            pred_traj = None
            eval_mask_cat3 = None

            if model is not None:
                try:
                    data_gpu = data.cuda()
                    data_gpu = model.match_token_map(data_gpu)
                    data_gpu = model.sample_pt_pred(data_gpu)
                    pred = model.inference(data_gpu)
                    pred_traj = pred['pred_traj'].cpu()
                    eval_mask_cat3 = (
                        data_gpu['agent']['valid_mask'][:, 10] &
                        (data_gpu['agent']['category'] == 3)
                    ).cpu()
                    # data를 CPU로
                    data = data_gpu.cpu()
                except Exception as e:
                    print(f"  [{i}] inference 실패: {e}")
                    pred_traj = None
                    eval_mask_cat3 = None

            region_tag = info.get('region', 'na') if info else 'na'
            out_path = os.path.join(args.output_dir,
                                     f'{i:05d}_{region_tag}_{scenario_id}.png')
            visualize_scenario(data, scenario_id,
                               pred_traj=pred_traj,
                               eval_mask_cat3=eval_mask_cat3,
                               output_path=out_path,
                               crop_radius=args.crop_radius,
                               corner_text=corner_text)

            if pred_traj is not None and eval_mask_cat3 is not None:
                em = eval_mask_cat3.numpy()
                if em.sum() > 0:
                    gt_future = data['agent']['position'].numpy()[:, 11:, :2]
                    pt = pred_traj.numpy()
                    valid_f = data['agent']['valid_mask'].numpy()[:, 11:]
                    ade_list = []
                    for j in range(len(em)):
                        if em[j]:
                            vs = np.where(valid_f[j])[0]
                            if len(vs) > 0:
                                ade_list.append(np.linalg.norm(
                                    pt[j, vs] - gt_future[j, vs], axis=-1).mean())
                    if ade_list:
                        print(f"  [{i}] {scenario_id}: "
                              f"agents={em.sum()}, "
                              f"ADE mean={np.mean(ade_list):.2f}m, "
                              f"median={np.median(ade_list):.2f}m — {out_path}")
                    else:
                        print(f"  [{i}] {scenario_id}: saved — {out_path}")
                else:
                    print(f"  [{i}] {scenario_id}: no eval agents — {out_path}")
            else:
                print(f"  [{i}] {scenario_id}: GT only — {out_path}")

            count += 1

    print(f"\n완료: {count}장 → {args.output_dir}/")


if __name__ == '__main__':
    main()
