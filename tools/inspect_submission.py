"""
submission.npz 내용 확인 스크립트 — 재추론 없이 파일만 열어서 구조/메타/샘플을 출력한다.

Usage:
    python tools/inspect_submission.py --submission submission.npz
    python tools/inspect_submission.py --submission submission.npz --scene <scene_key>  # 특정 scene만
    python tools/inspect_submission.py --submission shard1.npz shard2.npz               # 여러 shard
"""
import argparse
import json

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--submission', nargs='+', required=True)
    ap.add_argument('--scene', default=None, help='특정 scene 키의 ids/traj 상세 출력')
    ap.add_argument('--n_preview', type=int, default=5, help='scene 목록 미리보기 개수')
    args = ap.parse_args()

    arrays, scenes = {}, []
    for p in args.submission:
        with np.load(p, allow_pickle=False) as z:
            print(f'=== {p} ===')
            print(f'  전체 키 {len(z.files)}개')
            for k in z.files:
                if k == '__scenes__':
                    s = z[k].tolist()
                    scenes.extend(s)
                elif k == '__meta_json__':
                    meta = json.loads(str(z[k]))
                    print('  __meta_json__:')
                    print('   ', json.dumps(meta, indent=4, ensure_ascii=False).replace('\n', '\n    '))
                else:
                    arrays[k] = z[k]

    scene_keys = sorted({k.split('||')[0] for k in arrays})
    print(f'\n=== 요약 ===')
    print(f'scene 수(__scenes__ 선언): {len(scenes)}')
    print(f'scene 수(키에서 실제 추출): {len(scene_keys)}')

    total_agents = 0
    bad_shape = 0
    for s in scene_keys:
        ids = arrays.get(f'{s}||ids')
        traj = arrays.get(f'{s}||traj')
        if ids is None or traj is None:
            continue
        total_agents += len(ids)
        if traj.shape != (len(ids), 6, 80, 2):
            bad_shape += 1
    print(f'전체 agent(ids) 수: {total_agents}')
    print(f'shape 이상 scene 수: {bad_shape} (정상이면 0)')

    print(f'\n=== scene 목록 미리보기 (상위 {args.n_preview}개) ===')
    for s in scene_keys[:args.n_preview]:
        ids = arrays.get(f'{s}||ids')
        traj = arrays.get(f'{s}||traj')
        print(f'  {s}: ids{ids.shape if ids is not None else None} '
              f'traj{traj.shape if traj is not None else None} '
              f'dtype(ids={ids.dtype if ids is not None else None}, '
              f'traj={traj.dtype if traj is not None else None})')

    if args.scene:
        s = args.scene
        ids = arrays.get(f'{s}||ids')
        traj = arrays.get(f'{s}||traj')
        if ids is None:
            print(f'\n[!] scene "{s}" 을(를) 찾을 수 없습니다.')
            return
        print(f'\n=== scene "{s}" 상세 ===')
        print(f'ids ({ids.dtype}, shape={ids.shape}): {ids}')
        print(f'traj shape={traj.shape}, dtype={traj.dtype}')
        print(f'traj NaN/Inf 포함 여부: {not np.isfinite(traj).all()}')
        for row, aid in enumerate(ids[:3]):
            print(f'  agent id={aid}: mode0 첫스텝={traj[row, 0, 0]}, mode0 마지막스텝={traj[row, 0, -1]}')


if __name__ == '__main__':
    main()
