"""제출물 형식 검증기 — 참가자 자가검증 + 주최측 접수 게이트 (GT 불필요).

  python validate_submission.py --submission sub.npz [shard2.npz ...] \
      --manifest <test_public_manifest.json> \
      [--public_dir <test_public>]      # 물리 휴리스틱(좌표계·시간축) 활성화

검증 계층
  L0 안전   : 파일크기 cap, npy 헤더만 읽어 총 메모리 할당량 cap (디컴프레션 폭탄 차단)
  L1 스키마 : 키 쌍 완결성, dtype, 정확한 shape (N,6,80,2), NaN/Inf, scene 내 중복 id,
              shard 간 중복 scene 키
  L2 커버리지: manifest 의 모든 scene·agent 포함 (누락=FAIL, 여분=WARN)
  L3 물리    : (--public_dir) mode0 첫 스텝 vs 현재위치 거리 — 좌표계 오류(local frame) 검출,
              첫 스텝==현재위치 비율 — 시간축 off-by-one 의심 경고

종료코드 0=PASS(경고 가능), 1=FAIL. 주최측은 접수 시 동일 검사를 먼저 수행한다.
"""
import argparse
import json
import os
import pickle
import sys
import zipfile

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from challenge_rules import K_MODES, NUM_FUTURE_STEPS  # noqa: E402

# ── 안전 한도 ────────────────────────────────────────────────────────────────
MAX_FILE_MB = 500            # npz 파일 하나당
MAX_TOTAL_ALLOC_GB = 6.0     # 전체 배열 메모리 할당 합
MAX_SINGLE_ALLOC_GB = 1.0    # 단일 배열
MAX_AGENTS_PER_SCENE = 512
FRAME_MEDIAN_FAIL_M = 20.0   # mode0 첫 스텝-현재위치 median 거리 초과 시 FAIL
OFFBYONE_WARN_FRAC = 0.30    # 첫 스텝==현재위치(<1mm) 비율 초과 시 WARN
PHYS_SAMPLE_SCENES = 200


def _npy_header(zf, name):
    """데이터를 읽지 않고 npy 헤더에서 (shape, dtype) 파싱."""
    with zf.open(name) as f:
        version = np.lib.format.read_magic(f)
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
        else:
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(f)
    return shape, dtype


def l0_safety(paths, errors):
    total_alloc = 0
    for p in paths:
        mb = os.path.getsize(p) / 1e6
        if mb > MAX_FILE_MB:
            errors.append(f'L0: {os.path.basename(p)} 파일 {mb:.0f}MB > {MAX_FILE_MB}MB')
            continue
        try:
            zf = zipfile.ZipFile(p)
        except zipfile.BadZipFile:
            errors.append(f'L0: {os.path.basename(p)} 손상된 npz(zip)')
            continue
        for info in zf.infolist():
            try:
                shape, dtype = _npy_header(zf, info.filename)
            except Exception as e:
                errors.append(f'L0: {info.filename[:60]} npy 헤더 파싱 실패 ({e})')
                continue
            nbytes = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize if shape else dtype.itemsize
            if nbytes > MAX_SINGLE_ALLOC_GB * 1e9:
                errors.append(f'L0: {info.filename[:60]} 단일 배열 {nbytes/1e9:.1f}GB 초과')
            total_alloc += nbytes
    if total_alloc > MAX_TOTAL_ALLOC_GB * 1e9:
        errors.append(f'L0: 전체 배열 할당 {total_alloc/1e9:.1f}GB > {MAX_TOTAL_ALLOC_GB}GB')
    return total_alloc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--submission', nargs='+', required=True)
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--public_dir', default=None)
    args = ap.parse_args()

    errors, warns = [], []

    # ── L0 ──
    alloc = l0_safety(args.submission, errors)
    if errors:
        _report(errors, warns)
    print(f'[L0] 안전 검사 통과 (총 할당 {alloc/1e6:.0f}MB)')

    # ── 로드 + shard 충돌 ──
    arrays, scenes_declared, meta = {}, [], None
    for p in args.submission:
        with np.load(p, allow_pickle=False) as z:
            for k in z.files:
                if k == '__scenes__':
                    scenes_declared.extend(z[k].tolist())
                elif k == '__meta_json__':
                    try:
                        meta = json.loads(str(z[k]))
                    except Exception:
                        warns.append('__meta_json__ 파싱 실패')
                else:
                    if k in arrays:
                        errors.append(f'L1: shard 간 중복 키 {k[:70]}')
                    arrays[k] = z[k]
    if meta:
        print(f'[meta] {meta}')
        if str(meta.get('format_version', '1.0')) != '1.0':
            warns.append(f"format_version {meta.get('format_version')} != 1.0")
        for key in ('t_infer_ms', 'flops_gflops'):
            if key not in meta:
                warns.append(f'{key} 없음 — 예선 self-report 누락. '
                             'generate_submission.py 를 --no_measure 없이 실행하면 자동기록됨')
    else:
        warns.append('__meta_json__ 없음 (권장: format_version·seed·self-report 기록)')

    with open(args.manifest) as f:
        manifest = json.load(f)

    # ── 공허 입력 가드 — 빈 제출/빈 manifest 가 PASS 로 흘러가는 것 방지 ──
    scene_keys = {k.split('||')[0] for k in arrays}
    if len(manifest) == 0:
        errors.append('manifest 에 scene 0개 — manifest 파일/생성 과정을 확인하세요')
    if len(scene_keys) == 0:
        errors.append('제출물에 scene 0개 — 생성 단계 입력(데이터 경로)을 확인하세요')

    # ── L1 스키마 ──
    n_nan = 0
    for s in sorted(scene_keys):
        has_i, has_t = f'{s}||ids' in arrays, f'{s}||traj' in arrays
        if not (has_i and has_t):
            errors.append(f'L1: {s} 키 쌍 불완전 (ids={has_i}, traj={has_t})')
            continue
        ids, traj = arrays[f'{s}||ids'], arrays[f'{s}||traj']
        if not np.issubdtype(ids.dtype, np.integer):
            errors.append(f'L1: {s} ids dtype={ids.dtype} (정수형 필수)')
            continue
        if ids.ndim != 1 or len(set(ids.tolist())) != len(ids):
            errors.append(f'L1: {s} ids 1차원/중복 위반 (shape={ids.shape})')
            continue
        if len(ids) > MAX_AGENTS_PER_SCENE:
            errors.append(f'L1: {s} agent {len(ids)}개 > {MAX_AGENTS_PER_SCENE}')
            continue
        if not np.issubdtype(traj.dtype, np.floating):
            errors.append(f'L1: {s} traj dtype={traj.dtype} (float 필수)')
            continue
        want = (len(ids), K_MODES, NUM_FUTURE_STEPS, 2)
        if traj.shape != want:
            errors.append(f'L1: {s} traj shape {traj.shape} != {want}')
            continue
        if not np.isfinite(traj).all():
            n_nan += 1
            errors.append(f'L1: {s} NaN/Inf 포함')
    print(f'[L1] 스키마 검사: scene {len(scene_keys)}개, 오류 {sum(1 for e in errors if e.startswith("L1"))}건')

    # ── L2 커버리지 ──
    missing_scenes = sorted(set(manifest) - scene_keys)
    extra_scenes = sorted(scene_keys - set(manifest))
    if missing_scenes:
        errors.append(f'L2: manifest scene 누락 {len(missing_scenes)}건 (예: {missing_scenes[:3]})')
    if extra_scenes:
        warns.append(f'L2: manifest 외 scene {len(extra_scenes)}건 — 채점 시 무시됨')
    miss_agents = 0
    for s, need in manifest.items():
        if f'{s}||ids' not in arrays:
            continue
        have = set(int(x) for x in arrays[f'{s}||ids'])
        m = [a for a in need if a not in have]
        if m:
            miss_agents += len(m)
            if miss_agents <= 5:
                errors.append(f'L2: {s} agent 누락 {m[:5]}')
    if miss_agents > 5:
        errors.append(f'L2: … agent 누락 총 {miss_agents}건')
    print(f'[L2] 커버리지: scene 누락 {len(missing_scenes)} / agent 누락 {miss_agents} / 여분 scene {len(extra_scenes)}')

    # ── L3 물리 휴리스틱 ──
    # L1(스키마)만 유효하면 실행 — L2 커버리지 실패(부분 제출 스모크 등)와는 무관한 검사
    l1_bad = any(e.startswith('L1') for e in errors)
    if args.public_dir and not l1_bad:
        d0, exact0, n_pts = [], 0, 0
        for s in sorted(set(manifest) & scene_keys)[:PHYS_SAMPLE_SCENES]:
            try:
                with open(os.path.join(args.public_dir, s + '.pkl'), 'rb') as f:
                    agent = pickle.load(f)['agent']
            except Exception:
                continue
            pos = np.asarray(agent['position'], dtype=np.float64)[:, 10, :2]  # 현재위치
            ids, traj = arrays[f'{s}||ids'], np.asarray(arrays[f'{s}||traj'], dtype=np.float64)
            for r, aid in enumerate(ids):
                if aid >= len(pos):
                    continue
                dist = np.linalg.norm(traj[r, 0, 0] - pos[int(aid)])
                d0.append(dist)
                exact0 += int(dist < 1e-3)
                n_pts += 1
        if n_pts:
            med = float(np.median(d0))
            frac0 = exact0 / n_pts
            print(f'[L3] 물리: mode0 첫스텝-현재위치 median={med:.2f}m, 정확일치 비율={frac0:.1%} (표본 {n_pts})')
            if med > FRAME_MEDIAN_FAIL_M:
                errors.append(f'L3: 첫 스텝이 현재위치에서 median {med:.1f}m — '
                              f'좌표계 오류(local frame 제출?) 강한 의심')
            elif frac0 > OFFBYONE_WARN_FRAC:
                warns.append(f'L3: 첫 스텝==현재위치 비율 {frac0:.0%} — 시간축 off-by-one'
                             f'(t=+0.0s 부터 제출?) 의심. t=+0.1s~+8.0s 인지 확인 요망')
    elif args.public_dir:
        print('[L3] 스킵 (L1 스키마 오류 존재)')

    _report(errors, warns)


def _report(errors, warns):
    print()
    for w in warns:
        print(f'⚠ WARN: {w}')
    if errors:
        print(f'❌ FAIL — {len(errors)}건:')
        for e in errors[:20]:
            print(f'   {e}')
        if len(errors) > 20:
            print(f'   … 외 {len(errors)-20}건')
        sys.exit(1)
    print('✅ PASS — 제출 형식 유효' + (f' (경고 {len(warns)}건)' if warns else ''))
    sys.exit(0)


if __name__ == '__main__':
    main()
