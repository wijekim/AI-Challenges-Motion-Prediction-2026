"""
궤적 코드북(Trajectory Codebook) 생성 스크립트
=========================================================

전처리된 pkl 로부터 agent 모션 토큰(기본 2048)과 맵 토큰(기본 1024) 어휘를
k-means 클러스터링으로 생성한다. baseline 동봉 코드북(smart/tokens/)을
다른 데이터·크기로 재생성할 때 사용.

동작 요점: heading 점프(>1 rad) 보정, 시작/끝 프레임 valid 기준 추출,
token/token_all 은 동일 클러스터 평균에서 도출, 배치(torch.bmm) 추출.

사용법:
    python preprocess/generate_codebook.py \\
        --data_dir data/processed/train_half \\
        --output_dir ./tokens \\
        --agent_token_size 2048 \\
        --map_token_size 1024
"""

import argparse
import math
import os
import pickle
from collections import defaultdict
from typing import Dict, List

import numpy as np
import torch
from tqdm import tqdm


# ═══════════════════════════════════════════════════════════════════
# 유틸리티 (preprocess.py 원본 그대로)
# ═══════════════════════════════════════════════════════════════════

def cal_polygon_contour(x, y, theta, width, length):
    """preprocess.py 원본 함수 그대로. 반드시 array 입력."""
    left_front_x = x + 0.5 * length * np.cos(theta) - 0.5 * width * np.sin(theta)
    left_front_y = y + 0.5 * length * np.sin(theta) + 0.5 * width * np.cos(theta)
    left_front = np.column_stack((left_front_x, left_front_y))

    right_front_x = x + 0.5 * length * np.cos(theta) + 0.5 * width * np.sin(theta)
    right_front_y = y + 0.5 * length * np.sin(theta) - 0.5 * width * np.cos(theta)
    right_front = np.column_stack((right_front_x, right_front_y))

    right_back_x = x - 0.5 * length * np.cos(theta) + 0.5 * width * np.sin(theta)
    right_back_y = y - 0.5 * length * np.sin(theta) - 0.5 * width * np.cos(theta)
    right_back = np.column_stack((right_back_x, right_back_y))

    left_back_x = x - 0.5 * length * np.cos(theta) - 0.5 * width * np.sin(theta)
    left_back_y = y - 0.5 * length * np.sin(theta) + 0.5 * width * np.cos(theta)
    left_back = np.column_stack((left_back_x, left_back_y))

    polygon_contour = np.concatenate(
        (left_front[:, None, :], right_front[:, None, :],
         right_back[:, None, :], left_back[:, None, :]), axis=1)
    return polygon_contour  # (N, 4, 2)


def clean_heading(heading, valid_mask):
    """
    preprocess.py clean_heading 동일 로직.
    연속 프레임 간 heading 차이 > 1 rad이면 이전 값으로 대체.
    """
    heading = heading.clone()
    pi = torch.tensor(torch.pi)
    n_agents, n_frames = heading.shape

    heading_diff = torch.remainder(
        heading[:, :-1] - heading[:, 1:] + pi, 2 * pi) - pi
    valid_pairs = valid_mask[:, :-1] & valid_mask[:, 1:]

    for i in range(n_frames - 1):
        change_needed = (torch.abs(heading_diff[:, i]) > 1.0) & valid_pairs[:, i]
        heading[:, i + 1][change_needed] = heading[:, i][change_needed]

        if i < n_frames - 2:
            heading_diff[:, i + 1] = torch.remainder(
                heading[:, i + 1] - heading[:, i + 2] + pi, 2 * pi) - pi

    return heading


BBOX_SIZE = {'veh': (2.0, 4.8), 'ped': (1.0, 1.0), 'cyc': (1.0, 2.0)}
TYPE_MAP = {0: 'veh', 1: 'ped', 2: 'cyc'}


def to_torch(x):
    if isinstance(x, torch.Tensor):
        return x.clone()
    return torch.from_numpy(np.asarray(x))


# ═══════════════════════════════════════════════════════════════════
# 에이전트 토큰 샘플 추출 (벡터화, preprocess.py match_token 미러링)
# ═══════════════════════════════════════════════════════════════════

def extract_agent_samples_vectorized(data: dict, shift: int = 5
                                     ) -> Dict[str, List[np.ndarray]]:
    """
    preprocess.py match_token()과 동일한 방식으로
    에이전트 토큰 샘플을 배치 추출합니다.

    Returns:
        {cat: list of np.array(4, 2)} — endpoint contour in local frame
        {cat: list of np.array(shift+1, 4, 2)} — full sequence in local frame
    """
    agent = data['agent']
    pos = to_torch(agent['position'])[:, :, :2].to(torch.float)
    heading = to_torch(agent['heading']).to(torch.float)
    valid_mask = to_torch(agent['valid_mask']).bool()
    agent_types = to_torch(agent['type'])

    # heading 점프 보정
    heading = clean_heading(heading, valid_mask)

    num_agents, num_steps, _ = pos.shape
    endpoints = defaultdict(list)   # endpoint contours
    fullseqs = defaultdict(list)    # full (shift+1) sequences

    for cat_idx, cat in TYPE_MAP.items():
        cat_mask = agent_types == cat_idx
        if cat_mask.sum() == 0:
            continue

        width, length = BBOX_SIZE[cat]
        cat_pos = pos[cat_mask]           # (N, T, 2)
        cat_head = heading[cat_mask]      # (N, T)
        cat_valid = valid_mask[cat_mask]  # (N, T)
        n_cat = cat_pos.shape[0]

        # preprocess.py match_token과 동일하게
        # prev_pos/prev_heading를 토큰 체인으로 업데이트
        prev_pos = cat_pos[:, 0].clone()
        prev_heading = cat_head[:, 0].clone()

        for t in range(shift, num_steps, shift):
            # 시작/끝만 valid이면 됨 (중간 프레임 불필요)
            both_valid = cat_valid[:, t] & cat_valid[:, t - shift]
            if both_valid.sum() == 0:
                # prev 업데이트만 하고 넘어감
                prev_pos = cat_pos[:, t].clone()
                prev_heading = cat_head[:, t].clone()
                continue

            # ── 원본 match_token과 동일한 rot_mat 구성 ──
            theta = prev_heading
            cos_v, sin_v = theta.cos(), theta.sin()
            rot_mat = theta.new_zeros(n_cat, 2, 2)
            rot_mat[:, 0, 0] = cos_v
            rot_mat[:, 0, 1] = sin_v
            rot_mat[:, 1, 0] = -sin_v
            rot_mat[:, 1, 1] = cos_v
            # rot_mat: local → world (token @ rot_mat + prev_pos)
            # 역변환: world → local = (world - prev_pos) @ rot_mat^{-1}
            # rot_mat^{-1} = rot_mat.transpose(-1, -2)
            rot_mat_inv = rot_mat.transpose(-1, -2)

            # GT contour at time t → numpy (cal_polygon_contour가 numpy)
            cur_contour = cal_polygon_contour(
                cat_pos[:, t, 0].numpy(),
                cat_pos[:, t, 1].numpy(),
                cat_head[:, t].numpy(),
                width, length
            )  # (n_cat, 4, 2) in world

            # 월드 → 로컬 변환
            cur_contour_torch = torch.from_numpy(cur_contour).to(torch.float)
            # (n_cat, 4, 2) - (n_cat, 1, 2) → (n_cat, 4, 2)
            contour_rel = cur_contour_torch - prev_pos[:, None, :]
            # (n_cat, 4, 2) @ (n_cat, 2, 2) → (n_cat, 4, 2)
            contour_local = torch.bmm(
                contour_rel, rot_mat_inv)

            # valid한 에이전트의 endpoint 수집
            valid_idx = torch.where(both_valid)[0]
            for idx in valid_idx:
                endpoints[cat].append(
                    contour_local[idx].numpy().copy())

            # ── prev 업데이트 (원본 match_token과 동일) ──
            # 여기서는 코드북이 아직 없으므로 GT 기반 업데이트
            # (코드북 생성 시에는 GT가 최선의 reference)
            prev_pos = cat_pos[:, t].clone()
            prev_heading = cat_head[:, t].clone()

    return endpoints, fullseqs


def extract_agent_full_sequences(data: dict, shift: int = 5
                                 ) -> Dict[str, List[np.ndarray]]:
    """
    token_all용 full sequence (shift+1, 4, 2) 추출.
    각 shift 윈도우의 모든 프레임에서 contour를 로컬 좌표로 변환.
    """
    agent = data['agent']
    pos = to_torch(agent['position'])[:, :, :2].to(torch.float)
    heading = to_torch(agent['heading']).to(torch.float)
    valid_mask = to_torch(agent['valid_mask']).bool()
    agent_types = to_torch(agent['type'])

    heading = clean_heading(heading, valid_mask)
    num_agents, num_steps, _ = pos.shape
    fullseqs = defaultdict(list)

    for cat_idx, cat in TYPE_MAP.items():
        cat_mask = agent_types == cat_idx
        if cat_mask.sum() == 0:
            continue

        width, length = BBOX_SIZE[cat]
        cat_pos = pos[cat_mask]
        cat_head = heading[cat_mask]
        cat_valid = valid_mask[cat_mask]
        n_cat = cat_pos.shape[0]

        for t_start in range(0, num_steps - shift, shift):
            t_end = t_start + shift
            # both_valid = cat_valid[:, t_start] & cat_valid[:, t_end]
            both_valid = cat_valid[:, t_start:t_end+1].all(dim=1)
            if both_valid.sum() == 0:
                continue

            # 시작 프레임 기준 로컬 좌표계
            origin = cat_pos[:, t_start]       # (n_cat, 2)
            theta0 = cat_head[:, t_start]      # (n_cat,)
            cos_v, sin_v = theta0.cos(), theta0.sin()
            rot_mat_inv = theta0.new_zeros(n_cat, 2, 2)
            rot_mat_inv[:, 0, 0] = cos_v
            rot_mat_inv[:, 0, 1] = -sin_v
            rot_mat_inv[:, 1, 0] = sin_v
            rot_mat_inv[:, 1, 1] = cos_v

            valid_idx = torch.where(both_valid)[0]

            for idx in valid_idx:
                seq = np.zeros((shift + 1, 4, 2), dtype=np.float32)
                ok = True
                for sub, t in enumerate(range(t_start, t_end + 1)):
                    contour_w = cal_polygon_contour(
                        cat_pos[idx, t, 0:1].numpy(),
                        cat_pos[idx, t, 1:2].numpy(),
                        cat_head[idx, t:t+1].numpy(),
                        width, length
                    )  # (1, 4, 2)
                    contour_rel = (torch.from_numpy(contour_w[0]).to(torch.float)
                                   - origin[idx])
                    contour_local = contour_rel @ rot_mat_inv[idx].T
                    seq[sub] = contour_local.numpy()
                fullseqs[cat].append(seq)

    return fullseqs


# ═══════════════════════════════════════════════════════════════════
# 에이전트 코드북 생성
# ═══════════════════════════════════════════════════════════════════

def generate_agent_codebook(data_dir: str, output_path: str,
                            token_size: int = 2048, shift: int = 5,
                            max_samples: int = 500000):
    print("=" * 70)
    print("에이전트 궤적 코드북 생성")
    print("=" * 70)

    all_endpoints = defaultdict(list)
    all_fullseqs = defaultdict(list)
    data_files = sorted([
        f for f in os.listdir(data_dir)
        if f.endswith(('.pkl', '.pickle'))])

    if not data_files:
        raise FileNotFoundError(f"데이터 없음: {data_dir}")

    # max_samples cap 도달 시 정렬 순서 편향(예: 결합 데이터셋에서
    # 앞쪽 site만 샘플링) 방지를 위해 고정 시드로 셔플
    import random
    random.Random(42).shuffle(data_files)

    print(f"\n데이터 파일 수: {len(data_files)}")
    print(f"토큰 수: {token_size}, shift: {shift}")

    enough_ep = {cat: False for cat in TYPE_MAP.values()}
    enough_fs = {cat: False for cat in TYPE_MAP.values()}

    for fpath in tqdm(data_files, desc="샘플 추출"):
        if all(enough_ep.values()) and all(enough_fs.values()):
            break

        try:
            with open(os.path.join(data_dir, fpath), 'rb') as f:
                data = pickle.load(f)
        except Exception:
            continue

        if 'agent' not in data:
            continue

        # endpoint 추출
        if not all(enough_ep.values()):
            endpoints, _ = extract_agent_samples_vectorized(data, shift)
            for cat in endpoints:
                if not enough_ep[cat]:
                    all_endpoints[cat].extend(endpoints[cat])
                    if len(all_endpoints[cat]) >= max_samples:
                        all_endpoints[cat] = all_endpoints[cat][:max_samples]
                        enough_ep[cat] = True

        # full sequence 추출
        if not all(enough_fs.values()):
            fullseqs = extract_agent_full_sequences(data, shift)
            for cat in fullseqs:
                if not enough_fs[cat]:
                    all_fullseqs[cat].extend(fullseqs[cat])
                    if len(all_fullseqs[cat]) >= max_samples:
                        all_fullseqs[cat] = all_fullseqs[cat][:max_samples]
                        enough_fs[cat] = True

    # ── 클러스터링 ──
    codebook = {'token': {}, 'token_all': {}, 'traj': {}}

    for cat in ['veh', 'ped', 'cyc']:
        ep_samples = all_endpoints[cat]
        fs_samples = all_fullseqs[cat]

        if len(ep_samples) == 0:
            print(f"\n경고: '{cat}' 샘플 없음. 기본값 초기화.")
            codebook['token'][cat] = np.zeros(
                (token_size, 4, 2), dtype=np.float32)
            codebook['token_all'][cat] = np.zeros(
                (token_size, shift + 1, 4, 2), dtype=np.float32)
            codebook['traj'][cat] = np.zeros(
                (token_size, shift + 1, 2), dtype=np.float32)
            continue

        ep_array = np.array(ep_samples, dtype=np.float32)  # (N, 4, 2)
        print(f"\n[{cat}] endpoint 샘플: {len(ep_array)}, "
              f"fullseq 샘플: {len(fs_samples)}")

        # K-Means on endpoints (8D)
        print(f"  K-Means 클러스터링 (k={token_size})...")
        try:
            from sklearn.cluster import MiniBatchKMeans
            kmeans = MiniBatchKMeans(
                n_clusters=token_size,
                batch_size=min(10000, len(ep_array)),
                max_iter=100, n_init=3, random_state=42)
            flat = ep_array.reshape(len(ep_array), -1)
            labels = kmeans.fit_predict(flat)
        except ImportError:
            raise ImportError("sklearn 필요: pip install scikit-learn")

        # token과 token_all 모두 클러스터 평균에서 추출
        # → token_all[:, -1] == token 보장
        centroids_ep = np.zeros((token_size, 4, 2), dtype=np.float32)
        cluster_counts = np.zeros(token_size, dtype=np.int64)

        for k in range(token_size):
            mask = labels == k
            if mask.sum() > 0:
                centroids_ep[k] = ep_array[mask].mean(axis=0)
                cluster_counts[k] = mask.sum()

        codebook['token'][cat] = centroids_ep

        # token_all: fullseq의 endpoint로 다시 클러스터 배정 후 평균
        if len(fs_samples) > 0:
            fs_array = np.array(fs_samples, dtype=np.float32)  # (M, 6, 4, 2)
            fs_endpoints = fs_array[:, -1].reshape(len(fs_array), -1)
            ep_centroids_flat = centroids_ep.reshape(token_size, -1)

            # 가장 가까운 클러스터에 배정
            # 메모리 효율적으로 배치 처리
            batch_sz = 50000
            fs_labels = np.zeros(len(fs_array), dtype=np.int64)
            for i in range(0, len(fs_array), batch_sz):
                batch = fs_endpoints[i:i + batch_sz]
                dists = np.sum(
                    (batch[:, None, :] - ep_centroids_flat[None, :, :]) ** 2,
                    axis=-1)
                fs_labels[i:i + batch_sz] = np.argmin(dists, axis=-1)

            centroids_all = np.zeros(
                (token_size, shift + 1, 4, 2), dtype=np.float32)
            centroids_traj = np.zeros(
                (token_size, shift + 1, 2), dtype=np.float32)

            for k in range(token_size):
                mask = fs_labels == k
                if mask.sum() > 0:
                    cluster_fs = fs_array[mask]
                    centroids_all[k] = cluster_fs.mean(axis=0)
                    centroids_traj[k] = cluster_fs.mean(axis=0).mean(axis=1)
                else:
                    # fullseq가 없는 클러스터: endpoint에서 선형 보간
                    ep = centroids_ep[k]  # (4, 2)
                    for f in range(shift + 1):
                        ratio = f / shift
                        centroids_all[k, f] = ep * ratio
                    centroids_traj[k] = centroids_all[k].mean(axis=1)

            # endpoint 일관성 강제
            centroids_all[:, -1] = centroids_ep

            codebook['token_all'][cat] = centroids_all
            codebook['traj'][cat] = centroids_traj
        else:
            # fullseq가 없으면 endpoint만으로 구성
            centroids_all = np.zeros(
                (token_size, shift + 1, 4, 2), dtype=np.float32)
            centroids_all[:, -1] = centroids_ep
            codebook['token_all'][cat] = centroids_all
            codebook['traj'][cat] = np.zeros(
                (token_size, shift + 1, 2), dtype=np.float32)

        # 통계
        empty = (cluster_counts == 0).sum()
        active = cluster_counts[cluster_counts > 0]
        print(f"  완료! 빈 클러스터: {empty}, "
              f"크기: min={active.min()}, "
              f"median={np.median(active):.0f}, max={active.max()}")

    # 저장
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'wb') as f:
        pickle.dump(codebook, f)

    print(f"\n에이전트 코드북 저장: {output_path}")
    for key in codebook:
        for cat in codebook[key]:
            print(f"  ['{key}']['{cat}'] = {codebook[key][cat].shape}")

    return codebook


# ═══════════════════════════════════════════════════════════════════
# 맵 궤적 코드북 생성
# ═══════════════════════════════════════════════════════════════════

def interplating_polyline(polylines, heading, distance=0.5,
                          split_distance=5):
    """preprocess.py 원본 함수 (세그먼트 분할)"""
    from scipy.interpolate import interp1d

    dist_list = [[0]]
    poly_list = [[polylines[0]]]

    for i in range(1, polylines.shape[0]):
        d = np.sqrt(np.sum(
            (polylines[i, :2] - polylines[i - 1, :2]) ** 2))
        h_diff = min(
            abs(max(heading[i], heading[i-1]) -
                min(heading[i], heading[i-1])),
            abs(max(heading[i], heading[i-1]) -
                min(heading[i], heading[i-1]) + math.pi))

        if ((h_diff > math.pi/4 and d > 3) or
            (h_diff > math.pi/8 and d > 3) or
            (h_diff > 0.1 and d > 3) or d > 10):
            dist_list.append([0])
            poly_list.append([polylines[i]])
        else:
            dist_list[-1].append(dist_list[-1][-1] + d)
            poly_list[-1].append(polylines[i])

    multi_polylines_list = []
    for idx in range(len(dist_list)):
        if len(dist_list[idx]) < 2:
            continue
        dist_arr = np.array(dist_list[idx])
        poly_arr = np.array(poly_list[idx])

        # 중복 거리값 제거 → interp1d NaN 방지 (모델 preprocess.py와 동일 처리)
        keep = np.concatenate([[True], np.diff(dist_arr) > 0])
        dist_arr = dist_arr[keep]
        poly_arr = poly_arr[keep]
        if dist_arr.shape[0] < 2:
            continue

        fx = interp1d(dist_arr, poly_arr[:, 0])
        fy = interp1d(dist_arr, poly_arr[:, 1])

        new_dist = np.arange(0, dist_arr[-1], distance)
        new_dist = np.concatenate([new_dist, dist_arr[[-1]]])
        new_pts = np.vstack((fx(new_dist), fy(new_dist))).T

        # degenerate 세그먼트(보간점 1개) 방어: 모델 preprocess.py와 동일 처리로 일관성 유지
        if new_pts.shape[0] < 2:
            continue

        new_heading = np.arctan2(
            new_pts[1:, 1] - new_pts[:-1, 1],
            new_pts[1:, 0] - new_pts[:-1, 0])
        new_heading = np.concatenate([new_heading, new_heading[-1:]])

        new_pts_t = torch.from_numpy(new_pts)
        new_heading_t = torch.from_numpy(
            new_heading).unsqueeze(-1)
        new_poly = torch.cat([new_pts_t, new_heading_t], -1)

        polyline_size = int(split_distance / distance)  # 10

        multi = None
        if new_poly.shape[0] >= polyline_size + 1:
            multi = new_poly.unfold(0, polyline_size + 1, polyline_size)
            #multi = multi.transpose(1, 2)[:, ::5, :]  # sample every 5
            multi = multi.transpose(1, 2)       # (N, 11, 3) 유지

        final_idx = ((new_poly.shape[0] - (polyline_size + 1))
                     // polyline_size + 1) * polyline_size \
            if new_poly.shape[0] >= polyline_size + 1 else 0
        remainder = new_poly[final_idx:]

        if len(remainder) >= 3:
            indices = torch.linspace(
                0, len(remainder) - 1, steps=11).long()
            last = remainder[indices]
            if multi is not None:
                multi = torch.cat([multi, last.unsqueeze(0)], 0)
            else:
                multi = last.unsqueeze(0)

        if multi is not None:
            multi_polylines_list.append(multi)

    if len(multi_polylines_list) > 0:
        return torch.cat(multi_polylines_list, 0)
    return None


def extract_map_segments(data: dict) -> List[np.ndarray]:
    """맵 polyline 세그먼트를 로컬 좌표로 추출."""
    try:
        pt2pl = data[('map_point', 'to', 'map_polygon')]['edge_index']
        pt_pos = data['map_point']['position'][:, :2]
        pt_heading = data['map_point']['orientation']
    except (KeyError, TypeError):
        return []

    if isinstance(pt2pl, torch.Tensor):
        pt2pl = pt2pl.numpy()
    if isinstance(pt_pos, torch.Tensor):
        pt_pos = pt_pos.numpy()
    if isinstance(pt_heading, torch.Tensor):
        pt_heading = pt_heading.numpy()

    segments = []
    for poly_idx in np.unique(pt2pl[1]):
        mask = pt2pl[1] == poly_idx
        indices = pt2pl[0, mask]
        cur_pos = pt_pos[indices]
        cur_heading = pt_heading[indices]

        if len(cur_pos) < 3:
            continue

        result = interplating_polyline(cur_pos, cur_heading)
        if result is None:
            continue

        for seg in result:
            # seg: (num_points, 3) — [x, y, heading]
            pts = seg[:, :2].numpy()  # (num_points, 2)
            if len(pts) < 2:
                continue

            # 로컬 좌표 변환
            origin = pts[0].copy()
            theta = float(seg[0, 2])
            cos_t, sin_t = np.cos(theta), np.sin(theta)
            rot = np.array([[cos_t, sin_t], [-sin_t, cos_t]])
            pts_local = (pts - origin[None, :]) @ rot.T
            segments.append(pts_local.astype(np.float32))

    return segments


def generate_map_codebook(data_dir: str, output_path: str,
                          map_token_size: int = 1024, shift: int = 5,
                          max_samples: int = 500000):
    print("\n" + "=" * 70)
    print("맵 궤적 코드북 생성")
    print("=" * 70)

    all_segments = []
    data_files = sorted([
        f for f in os.listdir(data_dir)
        if f.endswith(('.pkl', '.pickle'))])

    if not data_files:
        raise FileNotFoundError(f"데이터 없음: {data_dir}")

    # max_samples cap 도달 시 정렬 순서 편향(예: 결합 데이터셋에서
    # 앞쪽 site만 샘플링) 방지를 위해 고정 시드로 셔플
    import random
    random.Random(42).shuffle(data_files)

    print(f"\n파일 수: {len(data_files)}, 토큰 수: {map_token_size}")

    for fpath in tqdm(data_files, desc="맵 세그먼트 추출"):
        if len(all_segments) >= max_samples:
            break
        try:
            with open(os.path.join(data_dir, fpath), 'rb') as f:
                data = pickle.load(f)
        except Exception:
            continue

        segs = extract_map_segments(data)
        all_segments.extend(segs)

    if not all_segments:
        print("경고: 맵 세그먼트 없음!")
        codebook = {'traj_src': np.zeros(
            (map_token_size, 11, 2), dtype=np.float32)}
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'wb') as f:
            pickle.dump(codebook, f)
        return codebook

    # 길이별 그룹핑 (대부분 3 또는 11 포인트)
    seg_by_len = defaultdict(list)
    for seg in all_segments[:max_samples]:
        seg_by_len[len(seg)].append(seg)

    # 가장 많은 길이를 기준으로 클러스터링
    dominant_len = max(seg_by_len, key=lambda k: len(seg_by_len[k]))
    target_segs = np.array(seg_by_len[dominant_len], dtype=np.float32)
    print(f"\n세그먼트 수: {len(all_segments)}, "
          f"주요 길이: {dominant_len} (n={len(target_segs)})")

    print(f"K-Means (k={map_token_size})...")
    try:
        from sklearn.cluster import MiniBatchKMeans
        flat = target_segs.reshape(len(target_segs), -1)
        kmeans = MiniBatchKMeans(
            n_clusters=map_token_size,
            batch_size=min(10000, len(flat)),
            max_iter=100, n_init=3, random_state=42)
        kmeans.fit(flat)
        centroids = kmeans.cluster_centers_.reshape(
            map_token_size, dominant_len, 2)
    except ImportError:
        raise ImportError("sklearn 필요: pip install scikit-learn")

    codebook = {'traj_src': centroids.astype(np.float32)}
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'wb') as f:
        pickle.dump(codebook, f)

    print(f"맵 코드북 저장: {output_path}")
    print(f"  traj_src.shape = {codebook['traj_src'].shape}")
    return codebook


# ═══════════════════════════════════════════════════════════════════
# 메인
# ═══════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description='궤적 코드북 생성')
    parser.add_argument('--data_dir', type=str, required=True)
    parser.add_argument('--output_dir', type=str, default='./tokens')
    parser.add_argument('--agent_token_size', type=int, default=2048)
    parser.add_argument('--map_token_size', type=int, default=1024)
    parser.add_argument('--shift', type=int, default=5)
    parser.add_argument('--max_samples', type=int, default=500000)
    parser.add_argument('--skip_agent', action='store_true')
    parser.add_argument('--skip_map', action='store_true')

    args = parser.parse_args()

    agent_path = os.path.join(
        args.output_dir,
        f'cluster_frame_{args.shift}_{args.agent_token_size}.pkl')
    map_path = os.path.join(
        args.output_dir, f'map_traj_token{args.shift}.pkl')

    print("궤적 코드북 생성기")
    print(f"  데이터: {args.data_dir}")
    print(f"  출력:   {args.output_dir}")

    os.makedirs(args.output_dir, exist_ok=True)

    if not args.skip_agent:
        generate_agent_codebook(
            args.data_dir, agent_path,
            args.agent_token_size, args.shift, args.max_samples)

    if not args.skip_map:
        generate_map_codebook(
            args.data_dir, map_path,
            args.map_token_size, args.shift, args.max_samples)

    print("\n완료!")


if __name__ == '__main__':
    main()
