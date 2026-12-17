"""
회전 씬 augmentation 후보 3개(flip / time-stretch / curvature-scale)의 실제 변환 함수.
아직 학습 파이프라인엔 안 넣은 상태 — 먼저 시각적으로 "어떻게 보이는지" 확인하기 위한 것.

전부 dict(HeteroData에서 뽑은 numpy 버전)를 받아서 변형된 복사본을 반환한다.
map_point까지 같이 변형해야 에이전트-맵 관계가 안 깨진다(flip에서 특히 중요).
"""
import copy
import numpy as np
import torch


def _wrap(rad):
    return (rad + np.pi) % (2 * np.pi) - np.pi


def _as_np(x):
    if isinstance(x, torch.Tensor):
        return x.cpu().numpy().copy()
    return np.asarray(x).copy()


def _prep(data):
    """deepcopy 후 agent/map_point의 좌표 관련 필드를 numpy로 변환해서 돌려준다.
    (원본 HeteroData가 torch 텐서라 numpy 연산과 안 맞아서 여기서 한 번 변환)"""
    out = copy.deepcopy(data)
    agent = out['agent']
    for k in ('position', 'heading', 'velocity', 'valid_mask'):
        if k in agent:
            agent[k] = _as_np(agent[k])
    agent['av_index'] = int(agent['av_index']) if not isinstance(agent['av_index'], int) else agent['av_index']
    mp = out['map_point']
    for k in ('position', 'orientation'):
        if k in mp:
            mp[k] = _as_np(mp[k])
    return out


def apply_flip(data, pivot_idx=10):
    """ego의 pivot_idx 시점 위치+헤딩을 지나는 직선(진행방향 축) 기준으로 전체 좌우 반전.
    에이전트 전체 + map_point 전체를 같이 반전시켜서 서로 관계가 안 깨지게 함."""
    out = _prep(data)
    agent = out['agent']
    av_index = int(agent['av_index'])
    ego_pos = agent['position'][av_index, pivot_idx, :2].copy()
    ego_theta = float(agent['heading'][av_index, pivot_idx])
    cos, sin = np.cos(ego_theta), np.sin(ego_theta)
    R_inv = np.array([[cos, sin], [-sin, cos]])   # world -> ego frame
    R_fwd = np.array([[cos, -sin], [sin, cos]])   # ego frame -> world

    def reflect_points(xy):
        local = (xy - ego_pos) @ R_inv.T
        local[..., 1] *= -1
        return local @ R_fwd.T + ego_pos

    def reflect_angle(theta):
        return _wrap(2 * ego_theta - theta)

    pos = agent['position']
    pos[..., :2] = reflect_points(pos[..., :2])
    agent['heading'] = reflect_angle(agent['heading'])
    if 'velocity' in agent:
        vel = agent['velocity']
        vxy = vel[..., :2]
        local = vxy @ R_inv.T
        local[..., 1] *= -1
        vel[..., :2] = local @ R_fwd.T

    mp = out['map_point']
    mp['position'][:, :2] = reflect_points(mp['position'][:, :2])
    mp['orientation'] = reflect_angle(mp['orientation'])
    return out


def apply_time_stretch(data, factor=1.5):
    """씬 전체(모든 에이전트 동시)를 factor배 느리게 리샘플링. 원본 앞부분
    (91/factor 스텝)만 사용해서 91스텝으로 늘려 채움 — 추가 데이터 불필요.
    map_point는 시간 개념이 없어서 안 건드림(정적 지도라 그대로 유지)."""
    out = _prep(data)
    agent = out['agent']
    num_agent, num_step, _ = agent['position'].shape
    src_idx = np.arange(num_step) / factor  # 출력 스텝 i가 참조할 원본(연속) 인덱스

    lo = np.floor(src_idx).astype(int).clip(0, num_step - 2)
    frac = (src_idx - lo)[None, :, None]

    new_pos = np.zeros_like(agent['position'])
    new_vel = np.zeros_like(agent['velocity']) if 'velocity' in agent else None
    new_valid = np.zeros((num_agent, num_step), dtype=bool)
    new_heading = np.zeros((num_agent, num_step))

    hi = (lo + 1).clip(0, num_step - 1)
    for a in range(num_agent):
        p0, p1 = agent['position'][a, lo], agent['position'][a, hi]
        new_pos[a] = p0 + (p1 - p0) * frac[0]
        if new_vel is not None:
            v0, v1 = agent['velocity'][a, lo], agent['velocity'][a, hi]
            new_vel[a] = v0 + (v1 - v0) * frac[0]
        # 헤딩은 원형(circular)이라 sin/cos으로 보간 후 각도 복원
        h0, h1 = agent['heading'][a, lo], agent['heading'][a, hi]
        cx = np.cos(h0) + (np.cos(h1) - np.cos(h0)) * frac[0, :, 0]
        sx = np.sin(h0) + (np.sin(h1) - np.sin(h0)) * frac[0, :, 0]
        new_heading[a] = np.arctan2(sx, cx)
        new_valid[a] = agent['valid_mask'][a, lo] & agent['valid_mask'][a, hi]

    agent['position'] = new_pos
    if new_vel is not None:
        agent['velocity'] = new_vel
    agent['heading'] = new_heading
    agent['valid_mask'] = new_valid
    return out


def apply_curvature_scale(data, factor=1.2, max_lateral_g=0.8, dt=0.1):
    """각 에이전트의 스텝별 헤딩 변화량(회전 강도)을 factor배로 스케일링하고, 그 새
    헤딩 방향으로 원래와 같은 이동거리만큼 위치를 재구성. 속도는 원본 그대로 유지하고
    "어느 방향으로 도는지"만 더 급하게/완만하게 바꾸는 것.
    변형 후 예상 횡가속도(v^2 * |dtheta|/dt / v = v*|dtheta|/dt)가 max_lateral_g를
    넘는 스텝은 factor를 1.0(무변형)으로 자동 되돌려서 물리적으로 과한 경우를 방지."""
    out = _prep(data)
    agent = out['agent']
    num_agent, num_step, _ = agent['position'].shape
    g = 9.81

    for a in range(num_agent):
        valid = agent['valid_mask'][a]
        idxs = np.where(valid)[0]
        if len(idxs) < 3:
            continue
        heading = agent['heading'][a].copy()
        pos = agent['position'][a].copy()

        dtheta = _wrap(np.diff(heading[idxs]))
        disp = pos[idxs][1:, :2] - pos[idxs][:-1, :2]
        step_dist = np.linalg.norm(disp, axis=-1)
        speed = step_dist / dt

        scaled_dtheta = dtheta * factor
        lateral_accel = speed * np.abs(scaled_dtheta) / dt
        safe_factor = np.where(lateral_accel > max_lateral_g * g, 1.0, factor)
        applied_dtheta = dtheta * safe_factor

        new_heading = heading[idxs].copy()
        new_pos_xy = pos[idxs, :2].copy()
        cum_extra = 0.0
        for k in range(len(idxs) - 1):
            cum_extra += (applied_dtheta[k] - dtheta[k])
            new_heading[k + 1] = _wrap(heading[idxs[k + 1]] + cum_extra)
            direction = np.array([np.cos(new_heading[k + 1]), np.sin(new_heading[k + 1])])
            new_pos_xy[k + 1] = new_pos_xy[k] + step_dist[k] * direction

        heading[idxs] = new_heading
        pos[idxs, :2] = new_pos_xy
        agent['heading'][a] = heading
        agent['position'][a] = pos

    return out
