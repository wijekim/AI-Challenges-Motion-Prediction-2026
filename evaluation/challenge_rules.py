"""챌린지 공통 규칙 — 참가자/주최측이 동일하게 사용하는 단일 소스.

Task: ego 주변 agent 미래궤적 예측
  입력  : 과거 1.0s + 현재 (11 step @10Hz) + HD map
  출력  : 미래 8.0s (80 step @10Hz) 궤적, agent 당 k=6 모드
  좌표계 : world 좌표 (pkl의 position과 동일 frame), xy 2D

평가 대상 agent (t=10 시점 관측 정보만으로 결정 — 참가자도 동일하게 계산 가능):
  1) 현재 시점(t=10)에 valid 한 agent
  2) ego(av_index) 제외
  3) type != 3  (3 = other/unknown/배경·패딩)
  4) 현재 시점 ego 와의 거리 <= EVAL_RADIUS_M (50m)
추가로 채점 시(주최측): GT 미래 80 step 중 valid step 이 1개 이상인 agent 만 채점.

제출 포맷 (submission.npz, np.savez_compressed / allow_pickle=False 로 로드 가능):
  "<scene>||ids"  : int64  (N,)          # pkl 내 agent row index (0-base)
  "<scene>||traj" : float32 (N, 6, 80, 2) # world xy, 10Hz, t=11..90
  "__scenes__"    : unicode (S,)          # scene 이름 목록 (pkl 파일명, 확장자 제외)
  * mode 0 = 대표(단일) 예측 → minADE_1 채점 대상
  * mode 0~5 전체 → minADE_6 채점 대상 (반드시 6개 모드 제출; k<6 이면 복제하여 6개로)
"""
import numpy as np

# ── 시간 구조 ────────────────────────────────────────────────────────────────
CURRENT_STEP = 10          # 현재 프레임 index (0.1s * 10)
NUM_HISTORICAL_STEPS = 11  # 과거 10 + 현재 1
NUM_FUTURE_STEPS = 80      # 8.0s @ 10Hz
NUM_TOTAL_STEPS = 91

# ── 평가 규칙 ────────────────────────────────────────────────────────────────
K_MODES = 6
EVAL_RADIUS_M = 50.0       # ego 기준 반경 (m)
EXCLUDED_TYPES = (3,)      # agent type: 0=vehicle, 1=pedestrian, 2=cyclist, 3=other/unknown

# ── Error Score (2차 평가) ───────────────────────────────────────────────────
TIME_FREE_MS = 100.0       # 이 이하 추론시간은 무벌점
TIME_PENALTY_DIV = 200.0   # 초과분 / 200 만큼 가중
FLOPS_CUTOFF_RATIO = 3.0   # baseline 대비 3배 초과 시 탈락 (1차 평가)
BASELINE_GFLOPS = 821.6    # 공식 baseline GFLOPs/scene (FLOPs cut-off 기준값, 단일 소스, 2026-07-28 재실측)


def _np(x):
    """torch tensor / list / ndarray -> ndarray (호환용)."""
    if hasattr(x, 'detach'):
        x = x.detach().cpu().numpy()
    return np.asarray(x)


def eval_agent_indices(agent: dict) -> np.ndarray:
    """pkl 의 agent dict 로부터 평가 대상 agent 의 row index 를 반환.

    t<=10 (관측 가능) 정보만 사용하므로 public(미래 제거) / private(GT 포함)
    어느 쪽에 적용해도 동일한 결과가 나온다.
    """
    valid = _np(agent['valid_mask']).astype(bool)          # (A, 91)
    pos = _np(agent['position']).astype(np.float64)        # (A, 91, >=2)
    atype = _np(agent['type']).astype(np.int64)            # (A,)
    av = int(_np(agent['av_index']))

    cur_valid = valid[:, CURRENT_STEP]
    ego_xy = pos[av, CURRENT_STEP, :2]
    dist = np.linalg.norm(pos[:, CURRENT_STEP, :2] - ego_xy[None], axis=-1)

    mask = cur_valid.copy()
    mask[av] = False                                       # ego 제외
    for t in EXCLUDED_TYPES:
        mask &= (atype != t)
    mask &= dist <= EVAL_RADIUS_M
    return np.where(mask)[0].astype(np.int64)


def gt_future(agent: dict):
    """private pkl 에서 GT 미래 (A,80,2) xy 와 valid (A,80) 를 반환."""
    pos = _np(agent['position']).astype(np.float64)
    valid = _np(agent['valid_mask']).astype(bool)
    return pos[:, NUM_HISTORICAL_STEPS:, :2], valid[:, NUM_HISTORICAL_STEPS:]


def error_score(minade1: float, minade6: float, t_infer_ms: float) -> float:
    """최종 Error Score = 1/2 (minADE_1 + minADE_6) * (1 + max(0, T-100)/200)."""
    penalty = 1.0 + max(0.0, t_infer_ms - TIME_FREE_MS) / TIME_PENALTY_DIV
    return 0.5 * (minade1 + minade6) * penalty


def scene_key(pkl_path: str) -> str:
    """pkl 경로 -> 제출 키 (파일명, 확장자 제외)."""
    import os
    return os.path.splitext(os.path.basename(pkl_path))[0]
