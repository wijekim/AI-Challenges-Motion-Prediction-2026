"""Baseline k=6 제출파일 생성기 — 공식 참조 구현.

참가자는 이 스크립트를 그대로 사용해 baseline 제출물을 만들 수 있고,
자체 모델로 교체할 경우 '제출 포맷'(challenge_rules.py docstring)만 지키면 된다.

동작 (scene 당):
  동일 장면을 k=6 개 replica 로 복제해 하나의 배치로 묶고, 한 번의
  autoregressive rollout 으로 6개 모드를 동시에 생성한다.
    - mode 0     : 결정적 top-1  (대표 예측 → minADE_1 채점 대상)
    - mode 1~5   : beam(top-5) 확률 다항 샘플링 (→ minADE_6 채점 대상)
  예측 대상 agent 는 challenge_rules.eval_agent_indices() 규칙 그대로.
  scene 별 시드 고정(--seed + scene index) → 재현 가능.

사용:
  python generate_submission.py --data_dir <test_public_dir> --out submission.npz
  (config/ckpt 는 기본값이 동봉된 공식 baseline 을 가리킴 — 자체 모델은 --ckpt 로 교체)
  (여러 GPU 병렬: --shard k --num_shards N 로 나눠 실행 후
   evaluate_submission.py 에 shard npz 들을 모두 전달)
"""
import argparse
import copy
import json
import os
import pickle
import sys
import time

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
# baseline 루트 자동 감지: 적용된 저장소에선 상위 디렉토리가 루트('..'),
# 주최측 작업 트리에선 '../baseline'. smart/ 패키지 존재 여부로 판별.
_BASELINE = next(p for p in (os.path.abspath(os.path.join(_HERE, '..')),
                             os.path.abspath(os.path.join(_HERE, '..', 'baseline')))
                 if os.path.isdir(os.path.join(p, 'smart', 'model')))
sys.path.insert(0, _HERE)
sys.path.insert(0, _BASELINE)

from torch_geometric.data import Batch  # noqa: E402

from challenge_rules import (K_MODES, NUM_FUTURE_STEPS, eval_agent_indices,  # noqa: E402
                             scene_key)
from smart.datasets.scalable_dataset import MultiDataset  # noqa: E402
from smart.model import SMART  # noqa: E402
from smart.transforms import WaymoTargetBuilder  # noqa: E402
from smart.utils.config import load_config_act  # noqa: E402
from smart.utils.log import Logging  # noqa: E402


# ──────────────────────────────────────────────────────────────────────────────
# 공용 헬퍼 (measure_inference_time.py / measure_flops.py 에서 재사용)
# ──────────────────────────────────────────────────────────────────────────────

def build_model(config_path: str, ckpt_path: str, device: str) -> SMART:
    cfg = load_config_act(config_path)
    model = SMART(cfg.Model)
    model.load_params_from_file(filename=ckpt_path, logger=Logging().log(level='DEBUG'))
    model.noise = False          # 맵토큰 argmin 선택(결정적). 학습시에만 top-8 노이즈 사용.
    model.encoder.replica_share_map = True   # k-replica 배치: 맵 인코딩 1회+타일 (수치 동일)
    model.eval()
    return model.to(device)


def build_dataset(data_dir: str) -> MultiDataset:
    return MultiDataset(root=None, split='val', raw_dir=[data_dir],
                        processed_dir=None, transform=WaymoTargetBuilder(11, 80))


def prepare_scene(ds: MultiDataset, idx: int):
    """scene 로드 + 챌린지 규칙에 따른 category 재부여.

    반환: (scene_key, eval_ids(np.int64), d0(HeteroData), num_agents)
    category 는 학습 시 의미를 유지한 채 결정적으로 재부여한다:
      평가 대상 agent = 3 (rollout + map attention 대상), ego = 5, 나머지 = 0.
    기본 WaymoTargetBuilder 의 category 부여는 미래 GT 를 참조하고(randperm 포함)
    GT 가 제거된 public test 에서는 동작하지 않으므로 반드시 여기서 덮어쓴다.
    """
    raw_path = ds.raw_paths[idx]
    scene = scene_key(raw_path)
    with open(raw_path, 'rb') as f:
        raw = pickle.load(f)
    ids = eval_agent_indices(raw['agent'])

    d0 = ds[idx]
    num_agents = d0['agent']['valid_mask'].shape[0]
    cat = torch.zeros_like(d0['agent']['category'])
    if len(ids) > 0:
        cat[torch.from_numpy(ids)] = 3
    cat[int(d0['agent']['av_index'])] = 5
    d0['agent']['category'] = cat
    return scene, ids, d0, num_agents


def make_batch(d0, k: int, device: str):
    """동일 장면 k-replica 배치 생성 (replica 0 = greedy 모드)."""
    reps = [copy.deepcopy(d0) for _ in range(k)]
    batch = Batch.from_data_list(reps)
    batch['agent']['av_index'] += batch['agent']['ptr'][:-1]
    return batch.to(device)


def rollout_n_for(model: SMART) -> int:
    """이 모델 설정으로 실제 생성할 replica 수. model_config.rollout_n_internal(기본 0=끔)이
    K_MODES보다 크면 그 값을, 아니면 K_MODES를 반환 — make_batch에 그대로 넘기면 됨."""
    n = getattr(model.encoder.agent_encoder, 'rollout_n_internal', 0) or 0
    return n if n > K_MODES else K_MODES


def _pair_dist(traj: torch.Tensor) -> torch.Tensor:
    """traj (A, N, T, 2) -> (A, N, N) 궤적 간 평균 L2 거리."""
    return (traj[:, :, None] - traj[:, None]).norm(dim=-1).mean(-1)


def select_kmedoids(traj: torch.Tensor, k_out: int) -> torch.Tensor:
    """traj (A, N, T, 2), N > k_out인 롤아웃 집합을 k_out개로 줄인다.
    mode 0 = 전체 N개의 medoid(나머지와 평균거리가 가장 작은 궤적), 1..k_out-1 = N개를
    k-medoids(k=k_out-1)로 묶었을 때의 대표(군집 크기 큰 순). 전부 실제로 생성된 궤적 중에서
    고르며 좌표를 합성하지 않는다."""
    A, N, T, _ = traj.shape
    D = _pair_dist(traj)                                    # (A, N, N)
    out = traj.new_zeros(A, k_out, T, 2)
    out[:, 0] = traj[torch.arange(A), D.sum(-1).argmin(-1)]
    k = k_out - 1
    for a in range(A):
        d = D[a]
        cen = [int(d.sum(-1).argmin())]
        while len(cen) < k:
            cen.append(int(d[:, cen].min(-1).values.argmax()))
        for _ in range(10):
            assign = d[:, cen].argmin(-1)
            new_cen = []
            for c in range(k):
                mem = (assign == c).nonzero(as_tuple=True)[0]
                new_cen.append(int(mem[d[mem][:, mem].sum(-1).argmin()]) if len(mem) else cen[c])
            if new_cen == cen:
                break
            cen = new_cen
        assign = d[:, cen].argmin(-1)
        order = torch.argsort(-torch.bincount(assign, minlength=k))
        out[a, 1:] = traj[a, [cen[int(o)] for o in order]]
    return out


def infer_batch(model: SMART, batch, num_agents: int, k: int, seed: int) -> torch.Tensor:
    """batch에 실제로 들어있는 replica 수(n_gen)만큼 1회 rollout → (num_agents, k, 80, 2) world xy.
    n_gen == k 면 기존과 동일(mode 0 = 결정적 top-1, 1..k-1 = beam 확률 샘플).
    n_gen > k 면(make_batch를 rollout_n_for()로 만든 경우) n_gen개를 전부 생성한 뒤
    select_kmedoids로 k개로 줄인다 — 이 축소도 이 함수(=측정되는 추론 구간) 안에서 끝난다."""
    dec = model.encoder.agent_encoder
    n_gen = batch.num_graphs
    torch.manual_seed(seed)
    dec.inference_sampling = 'sample'
    dec.inference_top1_row_mask = (batch['agent']['batch'] == 0)  # replica 0 = top-1(medoid 계산에도 포함되는 결정적 앵커)
    try:
        with torch.no_grad():
            d = model.match_token_map(batch)
            d = model.sample_pt_pred(d)
            pred = model.inference(d)
            traj = pred['pred_traj'].view(n_gen, num_agents, -1, 2)   # (n_gen, A, 80, 2)
    finally:
        dec.inference_sampling = 'top1'
        dec.inference_top1_row_mask = None
    traj = traj.permute(1, 0, 2, 3).contiguous()                      # (A, n_gen, 80, 2)
    if n_gen > k:
        traj = select_kmedoids(traj, k)                               # (A, k, 80, 2)
    return traj


def infer_sequential(model: SMART, d0, num_agents: int, k: int, seed: int,
                     device: str) -> torch.Tensor:
    """OOM fallback: 모드별 배치1 순차 rollout (결과 의미는 동일, 느림).
    k > K_MODES(=rollout_n_for 결과)로 호출되면 infer_batch와 동일하게 k-medoids로 K_MODES개로 줄인다."""
    dec = model.encoder.agent_encoder
    outs = []
    for m in range(k):
        data = Batch.from_data_list([copy.deepcopy(d0)])
        data['agent']['av_index'] += data['agent']['ptr'][:-1]
        data = data.to(device)
        torch.manual_seed(seed * 1000 + m)
        dec.inference_sampling = 'top1' if m == 0 else 'sample'
        dec.inference_top1_row_mask = None
        try:
            with torch.no_grad():
                d = model.match_token_map(data)
                d = model.sample_pt_pred(d)
                pred = model.inference(d)
                outs.append(pred['pred_traj'].view(num_agents, -1, 2))
        finally:
            dec.inference_sampling = 'top1'
    traj = torch.stack(outs, dim=1)                                # (A, k, 80, 2)
    if k > K_MODES:
        traj = select_kmedoids(traj, K_MODES)
    return traj


# ──────────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_dir', required=True, help='test_public pkl 디렉토리')
    ap.add_argument('--config', default=os.path.join(_BASELINE, 'configs/validation/validation_baseline_official_val.yaml'))
    ap.add_argument('--ckpt', default=os.path.join(_BASELINE, 'checkpoints/baseline.ckpt'))
    ap.add_argument('--out', default='submission.npz')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--limit', type=int, default=0, help='0=전체 (스모크테스트용)')
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--num_shards', type=int, default=1)
    ap.add_argument('--no_measure', action='store_true',
                    help='self-report T_infer/FLOPs 자동측정 생략 (스모크테스트/디버그용)')
    args = ap.parse_args()

    model = build_model(args.config, args.ckpt, args.device)
    ds = build_dataset(args.data_dir)
    n = len(ds)
    n_gen = rollout_n_for(model)
    print(f'scenes={n}, k={K_MODES}, rollout_n_internal={n_gen}, device={args.device}')

    arrays = {}
    scenes = []
    done = 0
    t_start = time.time()
    for idx in range(n):
        if idx % args.num_shards != args.shard:
            continue
        if args.limit and done >= args.limit:
            break
        scene, ids, d0, num_agents = prepare_scene(ds, idx)
        if len(ids) == 0:
            traj_np = np.zeros((0, K_MODES, NUM_FUTURE_STEPS, 2), dtype=np.float32)
        else:
            try:
                batch = make_batch(d0, n_gen, args.device)
                traj = infer_batch(model, batch, num_agents, K_MODES, args.seed + idx)
            except RuntimeError as e:
                if 'out of memory' not in str(e).lower():
                    raise
                torch.cuda.empty_cache()
                print(f'  [warn] OOM at {scene} -> sequential fallback')
                traj = infer_sequential(model, d0, num_agents, n_gen,
                                        args.seed + idx, args.device)
            traj_np = traj[torch.from_numpy(ids)].cpu().numpy().astype(np.float32)
            if not np.isfinite(traj_np).all():
                raise ValueError(f'NaN/Inf in prediction for scene {scene}')
        arrays[f'{scene}||ids'] = ids
        arrays[f'{scene}||traj'] = traj_np
        scenes.append(scene)
        done += 1
        if done % 25 == 0:
            dt = time.time() - t_start
            print(f'  [{done}] {dt:.1f}s elapsed ({dt/done*1000:.0f} ms/scene incl. IO)')

    meta = {
        'format_version': '1.0', 'k': K_MODES, 'seed': args.seed,
        'generator': 'baseline-reference', 'ckpt': os.path.basename(args.ckpt),
    }

    # ── self-report 연산량 자동측정 → meta 에 기록 ──────────────────────────────
    # 예선은 이 값(참가자 자가측정)으로 Error Score 를 산출한다. npz 하나에
    # 예측 + T_infer/FLOPs 가 함께 담기도록 여기서 자동 계산해 meta 에 넣는다.
    # sharded 실행은 shard 0 에만 기록(측정은 단일 GPU 규약) → 다른 shard 는 예측만.
    if args.no_measure or args.limit:
        print('[measure] 생략 (--no_measure/--limit) — 예선 제출 전 measure 실행 필요')
    elif args.shard != 0:
        print(f'[measure] shard {args.shard} 는 예측만 기록 (self-report 는 shard 0 담당)')
    else:
        from measure_flops import measure_flops as _measure_flops
        from measure_inference_time import measure_time as _measure_time
        print('[measure] self-report T_infer / FLOPs 자동측정 중 ...')
        tinfo = _measure_time(model, ds, args.device, args.seed)
        finfo = _measure_flops(model, ds, args.device)
        meta['t_infer_ms'] = round(tinfo['T_infer_mean_ms'], 3)
        meta['flops_gflops'] = round(finfo['gflops_per_scene_mean'], 3)
        meta['measure_device'] = tinfo['device']
        meta['measure_note'] = ('self-report(예선). 본선은 주최측이 동일 서버·GPU 에서 '
                                '재측정한 값으로 최종순위 확정')
        print(f"[measure] T_infer={meta['t_infer_ms']}ms, "
              f"FLOPs={meta['flops_gflops']}GFLOPs/scene ({meta['measure_device']})")

    arrays['__scenes__'] = np.array(scenes)
    arrays['__meta_json__'] = np.array(json.dumps(meta))
    np.savez_compressed(args.out, **arrays)
    print(f'saved {len(scenes)} scenes -> {args.out}')


if __name__ == '__main__':
    main()
