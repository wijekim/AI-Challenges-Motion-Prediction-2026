"""
챌린지 데이터(TFExample tfrecord) -> baseline 입력 pkl 전처리기.

입력: `data/train_data/{region}/{date}/*.tfrecord` (1 파일 = 1 시나리오)
주요 처리:
  시간 지평 crop: 원본은 past=150 / current=1 / future=150 (301 step, 30.1s @10Hz).
          모델은 11 historical(10 past+current) + 80 future = 91 step(9.1s)만 소비.
          → 현재시점 중심으로 past 마지막 10 + current + future 첫 80 = 91 step 으로 crop.
  재귀 파일 탐색(--input_root) 또는 파일 리스트(--file_list) 지원 (멀티프로세스 병렬).
  출력 pkl 이름에 상위 지역/날짜를 접두어로 넣어 flat 출력에서도 충돌 방지 + 지역 추적.

agent/map/traffic-light 추출, gap-fill(1-프레임 결측 보간), vector_repr 구성 포함.

Usage:
    # 재귀 전체
    python preprocess/dataset_preprocess.py --input_root data/train_data/jeju \
                                      --output_dir data/processed/jeju --num_workers 16
    # 파일 리스트 지정 방식
    python preprocess/dataset_preprocess.py --file_list <목록.txt> \
                                      --prefix_root data/train_data --output_dir data/processed/<이름> --num_workers 16
"""

import io
import os
import struct
import pickle
import hashlib
from argparse import ArgumentParser

import numpy as np
import torch
from tqdm import tqdm


# ── Type mappings ─────────────────────────────────────────────────

AGENT_TYPE_MAP = {0: 3, 1: 0, 2: 1, 3: 2, 4: 3}

ROADGRAPH_TYPE_MAP = {
    1: 16, 2: 16, 3: 16,
    6: 2, 7: 9, 8: 5, 9: 3, 10: 6, 11: 8, 12: 4, 13: 0,
    15: 12, 16: 12, 18: 15,
}

POLYGON_TYPE_MAP = {
    1: 0, 2: 0, 3: 1,
    6: 0, 7: 0, 8: 0, 9: 0, 10: 0, 11: 0, 12: 0, 13: 0,
    15: 0, 16: 0, 18: 3,
}

SIGNAL_STATE_MAP = {
    0: 3, 1: 0, 4: 0, 7: 0, 2: 2, 5: 2, 8: 2, 3: 1, 6: 1,
}

# 모델이 소비하는 (crop 후) 목표 차원 — 구/신 공통
NUM_PAST = 10          # historical 중 과거 프레임 수 (current 제외)
NUM_CURRENT = 1
NUM_FUTURE = 80
NUM_STEPS = NUM_PAST + NUM_CURRENT + NUM_FUTURE  # 91
NUM_HISTORICAL = NUM_PAST + NUM_CURRENT          # 11
MAX_POINT_MAGNITUDE = 20.0


# ── TFRecord parsing ─────────────────────────────────────────────

def read_tfrecord(file_path):
    with open(file_path, 'rb') as f:
        while True:
            length_bytes = f.read(8)
            if len(length_bytes) < 8:
                break
            length = struct.unpack('Q', length_bytes)[0]
            f.read(4)
            data = f.read(length)
            f.read(4)
            yield data


def _parse_varint(stream):
    result = 0
    shift = 0
    while True:
        b = stream.read(1)
        if not b:
            return None
        b = b[0]
        result |= (b & 0x7F) << shift
        if (b & 0x80) == 0:
            return result
        shift += 7


def _to_signed_int64(val):
    if val >= (1 << 63):
        val -= (1 << 64)
    return val


def _parse_field(stream):
    tag = _parse_varint(stream)
    if tag is None:
        return None, None, None
    field_number = tag >> 3
    wire_type = tag & 0x07
    if wire_type == 0:
        value = _parse_varint(stream)
    elif wire_type == 2:
        length = _parse_varint(stream)
        value = stream.read(length)
    elif wire_type == 5:
        value = stream.read(4)
    elif wire_type == 1:
        value = stream.read(8)
    else:
        value = None
    return field_number, wire_type, value


def parse_tf_example(record_bytes):
    features = {}
    stream = io.BytesIO(record_bytes)
    fn, wt, features_data = _parse_field(stream)
    fstream = io.BytesIO(features_data)
    while True:
        fn, wt, entry_data = _parse_field(fstream)
        if fn is None:
            break
        estream = io.BytesIO(entry_data)
        key = None
        value = None
        while True:
            efn, ewt, eval_ = _parse_field(estream)
            if efn is None:
                break
            if efn == 1:
                key = eval_.decode('utf-8')
            elif efn == 2:
                vstream = io.BytesIO(eval_)
                vfn, vwt, vval = _parse_field(vstream)
                if vfn == 1:
                    bstream = io.BytesIO(vval)
                    vals = []
                    while True:
                        bfn, bwt, bval = _parse_field(bstream)
                        if bfn is None:
                            break
                        vals.append(bval)
                    value = ('bytes', vals)
                elif vfn == 2:
                    flstream = io.BytesIO(vval)
                    all_floats = []
                    while True:
                        flfn, flwt, flval = _parse_field(flstream)
                        if flfn is None:
                            break
                        if flwt == 2:
                            n = len(flval) // 4
                            all_floats.extend(struct.unpack(f'{n}f', flval))
                        elif flwt == 5:
                            all_floats.append(struct.unpack('f', flval)[0])
                    value = ('float', np.array(all_floats, dtype=np.float32))
                elif vfn == 3:
                    i64stream = io.BytesIO(vval)
                    all_ints = []
                    while True:
                        i64fn, i64wt, i64val = _parse_field(i64stream)
                        if i64fn is None:
                            break
                        if i64wt == 2:
                            pstream = io.BytesIO(i64val)
                            while True:
                                v = _parse_varint(pstream)
                                if v is None:
                                    break
                                all_ints.append(_to_signed_int64(v))
                        elif i64wt == 0:
                            all_ints.append(_to_signed_int64(i64val))
                    value = ('int64', np.array(all_ints, dtype=np.int64))
        if key and value:
            features[key] = value
    return features


def get_feature(features, key, dtype='float'):
    if key not in features:
        if dtype == 'float':
            return np.array([], dtype=np.float32)
        elif dtype == 'int64':
            return np.array([], dtype=np.int64)
        else:
            return []
    return features[key][1]


# ── Agent extraction (crop 추가) ──────────────────────────────────────────────

def extract_agents(features, interpolate_gaps=True):
    """
    신규(301 step) / 구(91 step) TFExample -> 91 step agent dict.

    동적 차원 감지 + present-centered crop:
        past   : 실제 P 스텝 중 마지막 NUM_PAST(10) 만 사용 (P-10 .. P-1)
        current: 1
        future : 실제 F 스텝 중 첫 NUM_FUTURE(80) 만 사용 (0 .. 79)
      → 최종 (num_agents, 91) 다운스트림.
    """
    is_sdc = get_feature(features, 'state/is_sdc', 'int64')
    num_agents_padded = len(is_sdc)
    if num_agents_padded == 0:
        return None

    # ── 실제 past/future 길이 감지 ──
    past_valid_flat = get_feature(features, 'state/past/valid', 'int64')
    future_valid_flat = get_feature(features, 'state/future/valid', 'int64')
    if len(past_valid_flat) == 0 or len(future_valid_flat) == 0:
        return None
    if len(past_valid_flat) % num_agents_padded != 0 or len(future_valid_flat) % num_agents_padded != 0:
        return None
    P = len(past_valid_flat) // num_agents_padded
    F = len(future_valid_flat) // num_agents_padded
    if P < NUM_PAST or F < NUM_FUTURE:
        # 지평이 목표보다 짧으면 skip (신규 150/150, 구 10/80 모두 통과)
        return None
    past_sl = slice(P - NUM_PAST, P)   # 마지막 10
    fut_sl = slice(0, NUM_FUTURE)      # 첫 80

    def crop_valid(flat, length, sl):
        return flat.reshape(num_agents_padded, length)[:, sl]

    past_valid = crop_valid(past_valid_flat, P, past_sl)
    current_valid = get_feature(features, 'state/current/valid', 'int64').reshape(num_agents_padded, NUM_CURRENT)
    future_valid = crop_valid(future_valid_flat, F, fut_sl)
    all_valid = np.concatenate([past_valid, current_valid, future_valid], axis=1)  # (na, 91)

    # Agent filtering (원본과 동일: current step에서 visible한 에이전트만)
    agent_types_all = get_feature(features, 'state/type')
    real_agent_mask = (agent_types_all > 0) if len(agent_types_all) == num_agents_padded else np.ones(num_agents_padded, dtype=bool)
    current_step_valid = all_valid[:, NUM_PAST].astype(bool)
    sdc_mask = is_sdc.astype(bool)
    agent_has_data = (current_step_valid | sdc_mask) & real_agent_mask
    valid_indices = np.where(agent_has_data)[0]
    if len(valid_indices) == 0:
        return None

    num_agents = len(valid_indices)

    # State arrays (crop 적용)
    def get_state_array(name):
        past = get_feature(features, f'state/past/{name}').reshape(num_agents_padded, P)[:, past_sl]
        current = get_feature(features, f'state/current/{name}').reshape(num_agents_padded, NUM_CURRENT)
        future = get_feature(features, f'state/future/{name}').reshape(num_agents_padded, F)[:, fut_sl]
        return np.concatenate([past, current, future], axis=1)[valid_indices]

    x = get_state_array('x')
    y = get_state_array('y')
    z = get_state_array('z')
    bbox_yaw = get_state_array('bbox_yaw')
    vel_x = get_state_array('velocity_x')
    vel_y = get_state_array('velocity_y')
    length_arr = get_state_array('length')
    width_arr = get_state_array('width')
    height_arr = get_state_array('height')
    valid = all_valid[valid_indices].astype(bool)

    # 0-init -> valid 스텝만 채움 (센티넬 오염 방지)
    position = torch.zeros(num_agents, NUM_STEPS, 3, dtype=torch.float32)
    heading_tensor = torch.zeros(num_agents, NUM_STEPS, dtype=torch.float32)
    velocity = torch.zeros(num_agents, NUM_STEPS, 3, dtype=torch.float32)
    shape_tensor = torch.zeros(num_agents, NUM_STEPS, 3, dtype=torch.float32)
    valid_mask = torch.from_numpy(valid.copy())

    valid_t = torch.from_numpy(valid)
    position[:, :, 0][valid_t] = torch.from_numpy(x[valid]).float()
    position[:, :, 1][valid_t] = torch.from_numpy(y[valid]).float()
    position[:, :, 2][valid_t] = torch.from_numpy(z[valid]).float()
    heading_tensor[valid_t] = torch.from_numpy(bbox_yaw[valid]).float()
    velocity[:, :, 0][valid_t] = torch.from_numpy(vel_x[valid]).float()
    velocity[:, :, 1][valid_t] = torch.from_numpy(vel_y[valid]).float()
    shape_tensor[:, :, 0][valid_t] = torch.from_numpy(length_arr[valid]).float()
    shape_tensor[:, :, 1][valid_t] = torch.from_numpy(width_arr[valid]).float()
    shape_tensor[:, :, 2][valid_t] = torch.from_numpy(height_arr[valid]).float()

    # Gap interpolation (1-프레임 갭)
    if interpolate_gaps:
        gap_mask = torch.zeros_like(valid_mask)
        gap_mask[:, 1:-1] = (
            (~valid_mask[:, 1:-1]) &
            valid_mask[:, :-2] &
            valid_mask[:, 2:]
        )
        if gap_mask.any():
            prev_pos = torch.roll(position, 1, dims=1)
            next_pos = torch.roll(position, -1, dims=1)
            position[gap_mask] = 0.5 * (prev_pos[gap_mask] + next_pos[gap_mask])
            heading_tensor[gap_mask] = torch.atan2(
                next_pos[gap_mask][:, 1] - prev_pos[gap_mask][:, 1],
                next_pos[gap_mask][:, 0] - prev_pos[gap_mask][:, 0],
            )
            prev_vel = torch.roll(velocity, 1, dims=1)
            next_vel = torch.roll(velocity, -1, dims=1)
            velocity[gap_mask] = 0.5 * (prev_vel[gap_mask] + next_vel[gap_mask])
            shape_tensor[gap_mask] = torch.roll(shape_tensor, 1, dims=1)[gap_mask]
            valid_mask[gap_mask] = True

    # vector_repr (원본 get_agent_features와 동일)
    valid_mask[:, 1:NUM_HISTORICAL] = (
        valid_mask[:, :NUM_HISTORICAL - 1] & valid_mask[:, 1:NUM_HISTORICAL]
    )
    valid_mask[:, 0] = False

    # Metadata
    if len(agent_types_all) == num_agents_padded:
        agent_types_raw = agent_types_all[valid_indices]
    else:
        agent_types_raw = np.zeros(num_agents, dtype=np.float32)
    agent_type = torch.tensor(
        [AGENT_TYPE_MAP.get(int(t), 3) for t in agent_types_raw], dtype=torch.uint8)

    agent_ids_raw = get_feature(features, 'state/id')
    if len(agent_ids_raw) == num_agents_padded:
        agent_ids = [float(agent_ids_raw[i]) for i in valid_indices]
    else:
        agent_ids = [float(i) for i in range(num_agents)]

    sdc_flags = is_sdc[valid_indices]
    sdc_idx = np.where(sdc_flags == 1)[0]
    av_index = int(sdc_idx[0]) if len(sdc_idx) > 0 else 0

    predict_mask = torch.zeros(num_agents, NUM_STEPS, dtype=torch.bool)
    current_valid_bool = valid_mask[:, NUM_PAST]
    for i in range(num_agents):
        if current_valid_bool[i]:
            predict_mask[i, NUM_HISTORICAL:] = valid_mask[i, NUM_HISTORICAL:]

    category = torch.zeros(num_agents, dtype=torch.uint8)

    return {
        'num_nodes': num_agents,
        'av_index': av_index,
        'valid_mask': valid_mask,
        'predict_mask': predict_mask,
        'id': agent_ids,
        'type': agent_type,
        'category': category,
        'position': position,
        'heading': heading_tensor,
        'velocity': velocity,
        'shape': shape_tensor,
    }


# ── Map extraction ────────────────────────────────────────────────

def extract_map(features, traffic_light_lane_map=None):
    xyz = get_feature(features, 'roadgraph_samples/xyz').reshape(-1, 3)
    direction = get_feature(features, 'roadgraph_samples/dir').reshape(-1, 3)
    rg_type = get_feature(features, 'roadgraph_samples/type', 'int64')
    rg_id = get_feature(features, 'roadgraph_samples/id', 'int64')
    rg_valid = get_feature(features, 'roadgraph_samples/valid', 'int64')

    if len(rg_valid) == 0:
        return _empty_map_data()

    valid_mask = rg_valid == 1
    skip_types = {17, 19}
    keep_mask = valid_mask & np.array([t not in skip_types for t in rg_type])
    xyz = xyz[keep_mask]
    direction = direction[keep_mask]
    rg_type = rg_type[keep_mask]
    rg_id = rg_id[keep_mask]

    if len(rg_id) == 0:
        return _empty_map_data()

    unique_ids = []
    seen = set()
    for fid in rg_id:
        if fid not in seen:
            unique_ids.append(fid)
            seen.add(fid)

    num_polygons = len(unique_ids)
    id_to_idx = {fid: idx for idx, fid in enumerate(unique_ids)}
    polygon_type = torch.zeros(num_polygons, dtype=torch.uint8)
    polygon_light_type = torch.ones(num_polygons, dtype=torch.uint8) * 3

    point_positions = []
    point_orientations = []
    point_magnitudes = []
    point_heights = []
    point_types = []
    point_to_polygon_src = []
    point_to_polygon_dst = []
    point_count = 0

    for fid in unique_ids:
        idx = id_to_idx[fid]
        mask = rg_id == fid
        pts = xyz[mask]
        types = rg_type[mask]

        if len(pts) < 2:
            polygon_type[idx] = POLYGON_TYPE_MAP.get(int(types[0]), 0)
            continue

        first_type = int(types[0])
        polygon_type[idx] = POLYGON_TYPE_MAP.get(first_type, 0)
        point_type_val = ROADGRAPH_TYPE_MAP.get(first_type, 14)

        if traffic_light_lane_map and fid in traffic_light_lane_map:
            polygon_light_type[idx] = traffic_light_lane_map[fid]

        positions = pts[:-1, :3]
        vectors = pts[1:] - pts[:-1]
        orientations = np.arctan2(vectors[:, 1], vectors[:, 0])
        magnitudes = np.linalg.norm(vectors[:, :2], axis=1)
        heights = vectors[:, 2]

        keep = magnitudes <= MAX_POINT_MAGNITUDE
        if not keep.all():
            positions = positions[keep]
            orientations = orientations[keep]
            magnitudes = magnitudes[keep]
            heights = heights[keep]

        n_pts = len(positions)
        if n_pts == 0:
            continue

        point_positions.append(torch.from_numpy(positions).float())
        point_orientations.append(torch.from_numpy(orientations).float())
        point_magnitudes.append(torch.from_numpy(magnitudes).float())
        point_heights.append(torch.from_numpy(heights).float())
        point_types.append(torch.full((n_pts,), point_type_val, dtype=torch.uint8))
        point_to_polygon_src.append(torch.arange(point_count, point_count + n_pts, dtype=torch.long))
        point_to_polygon_dst.append(torch.full((n_pts,), idx, dtype=torch.long))
        point_count += n_pts

    if point_count == 0:
        return _empty_map_data()

    return {
        'map_polygon': {
            'num_nodes': num_polygons,
            'type': polygon_type,
            'light_type': polygon_light_type,
        },
        'map_point': {
            'num_nodes': point_count,
            'position': torch.cat(point_positions, dim=0),
            'orientation': torch.cat(point_orientations, dim=0),
            'magnitude': torch.cat(point_magnitudes, dim=0),
            'height': torch.cat(point_heights, dim=0),
            'type': torch.cat(point_types, dim=0),
        },
        ('map_point', 'to', 'map_polygon'): {
            'edge_index': torch.stack([
                torch.cat(point_to_polygon_src, dim=0),
                torch.cat(point_to_polygon_dst, dim=0),
            ], dim=0),
        },
        ('map_polygon', 'to', 'map_polygon'): {
            'edge_index': torch.zeros(2, 0, dtype=torch.long),
            'type': torch.zeros(0, dtype=torch.uint8),
        },
    }


def _empty_map_data():
    return {
        'map_polygon': {
            'num_nodes': 0,
            'type': torch.tensor([], dtype=torch.uint8),
            'light_type': torch.tensor([], dtype=torch.uint8),
        },
        'map_point': {
            'num_nodes': 0,
            'position': torch.zeros(0, 3, dtype=torch.float32),
            'orientation': torch.tensor([], dtype=torch.float32),
            'magnitude': torch.tensor([], dtype=torch.float32),
            'height': torch.tensor([], dtype=torch.float32),
            'type': torch.tensor([], dtype=torch.uint8),
        },
        ('map_point', 'to', 'map_polygon'): {
            'edge_index': torch.zeros(2, 0, dtype=torch.long),
        },
        ('map_polygon', 'to', 'map_polygon'): {
            'edge_index': torch.zeros(2, 0, dtype=torch.long),
            'type': torch.zeros(0, dtype=torch.uint8),
        },
    }


# ── Traffic light extraction ──────────────────────────────────────

def extract_traffic_lights(features):
    current_id = get_feature(features, 'traffic_light_state/current/id', 'int64')
    current_state = get_feature(features, 'traffic_light_state/current/state', 'int64')
    current_valid = get_feature(features, 'traffic_light_state/current/valid', 'int64')

    lane_light_map = {}
    if len(current_id) == 0:
        return lane_light_map

    n_lights = min(len(current_id), len(current_state))
    if len(current_valid) > 0:
        n_lights = min(n_lights, len(current_valid))

    for i in range(n_lights):
        if len(current_valid) > i and current_valid[i] == 0:
            continue
        lane_light_map[current_id[i]] = SIGNAL_STATE_MAP.get(int(current_state[i]), 3)

    return lane_light_map


# ── Main processing ──────────────────────────────────────────────────────────

def process_example(record_bytes, interpolate_gaps=True):
    features = parse_tf_example(record_bytes)

    scenario_id_raw = get_feature(features, 'scenario/id', 'bytes')
    if scenario_id_raw and len(scenario_id_raw) > 0:
        scenario_id = scenario_id_raw[0].decode('utf-8', errors='replace')
    else:
        scenario_id = hashlib.md5(record_bytes[:1000]).hexdigest()[:16]

    agent = extract_agents(features, interpolate_gaps=interpolate_gaps)
    if agent is None:
        return None, None

    traffic_light_map = extract_traffic_lights(features)
    map_data = extract_map(features, traffic_light_map)

    data = {
        'scenario_id': scenario_id,
        'city': np.float64(10086),
        'agent': agent,
    }
    data.update(map_data)
    return scenario_id, data


def process_tfrecord_file(input_path, output_dir, interpolate_gaps=True, prefix=""):
    """단일 tfrecord -> pkl(들). 신규는 1 record/file 이지만 다중도 안전 처리."""
    basename = os.path.splitext(os.path.basename(input_path))[0]
    if prefix:
        basename = f"{prefix}__{basename}"
    count = 0
    written = 0
    try:
        for record_bytes in read_tfrecord(input_path):
            scenario_id, data = process_example(record_bytes, interpolate_gaps=interpolate_gaps)
            if data is None:
                count += 1
                continue
            out_name = f"{basename}_{count:04d}.pkl"
            with open(os.path.join(output_dir, out_name), 'wb') as f:
                pickle.dump(data, f)
            count += 1
            written += 1
    except Exception as e:  # noqa: BLE001  — 손상 파일 1개가 전체 job 죽이지 않도록
        return (input_path, 0, repr(e))
    return (input_path, written, None)


# 파일 리스트 항목: (path, prefix) 튜플. 모듈 최상위 worker (pickle 가능).
def _worker(item, output_dir, interpolate_gaps):
    path, prefix = item
    return process_tfrecord_file(path, output_dir, interpolate_gaps, prefix)


def _region_date_prefix(path, input_root):
    """상위 지역/날짜를 prefix로 (예: jeju_2025-02-20). input_root 기준 상대경로 앞 2 컴포넌트."""
    rel = os.path.relpath(path, input_root)
    parts = rel.split(os.sep)
    if len(parts) >= 3:      # region/date/file.tfrecord
        return f"{parts[0]}_{parts[1]}"
    if len(parts) == 2:      # date/file.tfrecord
        return parts[0]
    return ""


def discover_files(input_root):
    files = []
    for dirpath, _dirnames, filenames in os.walk(input_root):
        for fn in filenames:
            if fn.endswith('.tfrecord'):
                files.append(os.path.join(dirpath, fn))
    files.sort()
    return files


if __name__ == "__main__":
    from functools import partial
    import multiprocessing

    parser = ArgumentParser()
    parser.add_argument('--input_root', type=str, default=None,
                        help='재귀 탐색 루트 (예: data/train_data/jeju)')
    parser.add_argument('--file_list', type=str, default=None,
                        help='줄당 tfrecord 경로 파일. --prefix_root와 함께 prefix 자동 생성')
    parser.add_argument('--prefix_root', type=str, default='data/train_data',
                        help='file_list 사용 시 prefix 계산 기준 루트')
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--num_workers', type=int, default=1)
    parser.add_argument('--no_gap_fill', action='store_true',
                        help='1-프레임 갭 보간 비활성화')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    interpolate = not args.no_gap_fill

    # 파일 목록 + prefix 구성
    items = []
    if args.file_list:
        with open(args.file_list) as f:
            paths = [ln.strip() for ln in f if ln.strip()]
        for p in paths:
            items.append((p, _region_date_prefix(p, args.prefix_root)))
    elif args.input_root:
        for p in discover_files(args.input_root):
            items.append((p, _region_date_prefix(p, args.input_root)))
    else:
        raise SystemExit("--input_root 또는 --file_list 필요")

    print(f"Found {len(items)} tfrecord files")
    print(f"Gap interpolation: {'OFF' if args.no_gap_fill else 'ON'}")
    print(f"Output: {args.output_dir}")

    total_written = 0
    errors = []
    if args.num_workers > 1:
        func = partial(_worker, output_dir=args.output_dir, interpolate_gaps=interpolate)
        with multiprocessing.Pool(args.num_workers) as pool:
            for res in tqdm(pool.imap_unordered(func, items, chunksize=8), total=len(items)):
                _path, w, err = res
                total_written += w
                if err:
                    errors.append((_path, err))
    else:
        for item in tqdm(items):
            _path, w, err = _worker(item, args.output_dir, interpolate)
            total_written += w
            if err:
                errors.append((_path, err))

    print(f"\nProcessed {total_written} scenarios -> {args.output_dir}")
    if errors:
        print(f"⚠️  {len(errors)} files errored (first 5):")
        for p, e in errors[:5]:
            print(f"   {p}: {e}")
